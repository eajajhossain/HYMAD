
# HyMaD — NOTEBOOK 1: SIGNATURE ENSEMBLE (TEMPORAL LightGBM)


import os
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (accuracy_score, f1_score,
                              roc_auc_score, confusion_matrix)

#  Output directory 
OUT_DIR = "/kaggle/working/trained_models/signature_ensemble"
os.makedirs(OUT_DIR, exist_ok=True)


# STEP 1 — Auto-discover  files

BODMAS_META = None
BODMAS_NPZ  = None

for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        full = os.path.join(root, f)

        # YOUR metadata file is named: bodmas_metadata.csv
        if f == "bodmas_metadata.csv" and BODMAS_META is None:
            BODMAS_META = full

        # YOUR feature file is named: bodmas.npz (NOT bluehex.npz!)
        if f == "bodmas.npz" and BODMAS_NPZ is None:
            BODMAS_NPZ = full

if BODMAS_META is None:
    raise RuntimeError(
        "bodmas_metadata.csv not found under /kaggle/input.\n"
        "Check that the 'bodmas metadata' dataset is added to this notebook."
    )
if BODMAS_NPZ is None:
    raise RuntimeError(
        "bodmas.npz not found under /kaggle/input.\n"
        "Check that the 'bodmas npz' dataset is added to this notebook."
    )

print(f"Metadata : {BODMAS_META}")
print(f"Features : {BODMAS_NPZ}")




# STEP 2 — Load metadata
#
#  CSV has EXACTLY 3 columns:
#   sha | timestamp | family
#
# family = NaN   → benign  (label 0)
# family = name  → malware (label 1)

metadata = pd.read_csv(BODMAS_META)

print(f"\nMetadata shape : {metadata.shape}")
print(f"Columns        : {list(metadata.columns)}")

# Validate columns exist
for col in ('sha', 'timestamp', 'family'):
    if col not in metadata.columns:
        raise RuntimeError(
            f"Column '{col}' not found.\n"
            f"Actual columns: {list(metadata.columns)}"
        )

# Build label from family column
# NaN family = benign (0), any family name = malware (1)
metadata['label'] = metadata['family'].notna().astype(int)

print(f"\nLabel distribution:")
print(f"  0 = benign  (family is NaN)  : {(metadata['label']==0).sum():>7,}")
print(f"  1 = malware (family has name) : {(metadata['label']==1).sum():>7,}")

y = metadata['label'].values.astype(int)


# STEP 3 — Load features from bluehex.npz

print(f"\nLoading features from {BODMAS_NPZ} ...")
features = np.load(BODMAS_NPZ, allow_pickle=True)
print(f"NPZ keys: {list(features.keys())}")

X = None
for key in ('X', 'arr_0', 'data', 'features', 'x'):
    if key in features:
        X = features[key]
        print(f"Loaded key '{key}': shape={X.shape} dtype={X.dtype}")
        break

if X is None:
    raise RuntimeError(
        f"No recognised key in bluehex.npz.\n"
        f"Keys found: {list(features.keys())}\n"
        f"Expected one of: X, arr_0, data, features"
    )

# Convert sparse matrix to dense if needed
if hasattr(X, 'toarray'):
    print("Converting sparse matrix to dense array...")
    X = X.toarray()

X = X.astype(np.float32)
print(f"Feature matrix : shape={X.shape}  dtype={X.dtype}")

# Sanity check: rows must match metadata
if X.shape[0] != len(metadata):
    raise RuntimeError(
        f"Row mismatch: X has {X.shape[0]} rows, "
        f"metadata has {len(metadata)} rows."
    )
print(f"Row alignment  : OK — {X.shape[0]:,} samples\n")


# STEP 4 — Temporal split (TESSERACT protocol)

dates  = pd.to_datetime(metadata['timestamp'], errors='coerce')
CUTOFF = pd.Timestamp("2020-06-01", tz='UTC')   # timezone-aware to match your data

train_mask = dates < CUTOFF
test_mask  = dates >= CUTOFF

X_train = X[train_mask]
y_train = y[train_mask]
X_test  = X[test_mask]
y_test  = y[test_mask]

nat_count = dates.isna().sum()

print(f"Temporal split at {CUTOFF.date()}  (TESSERACT protocol):")
print(f"  Train : {len(X_train):>7,} samples  "
      f"(malware={y_train.sum():,}  benign={(y_train==0).sum():,})")
print(f"  Test  : {len(X_test):>7,} samples  "
      f"(malware={y_test.sum():,}  benign={(y_test==0).sum():,})")
print(f"  NaT   : {nat_count:>7,} samples excluded (no timestamp)")
print(f"  Train fraction: {len(X_train)/(len(X_train)+len(X_test)):.1%}\n")

if len(X_test) == 0:
    raise RuntimeError("Test set is empty. Check timestamp column format.")


# STEP 5 — Train 10 LightGBM models

SEEDS           = [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021]
REGULARISATIONS = [0.01, 0.01, 0.05, 0.05, 0.10,
                   0.10, 0.01, 0.05, 0.10, 0.01]

models     = []
train_data = lgb.Dataset(X_train, label=y_train)

print(f"Training 10 LightGBM models ...")
print("-" * 55)

for i, (seed, reg) in enumerate(zip(SEEDS, REGULARISATIONS)):
    params = {
        'objective':        'binary',
        'metric':           'auc',
        'boosting_type':    'gbdt',
        'num_leaves':       31,
        'learning_rate':    0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq':     5,
        'lambda_l2':        reg,
        'random_state':     seed,
        'verbose':          -1,
    }
    print(f"  Model {i:2d}  seed={seed:<5}  λ={reg} ...", end=" ", flush=True)
    model = lgb.train(
        params,
        train_data,
        num_boost_round=100,
        valid_sets=[train_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=20, verbose=False),
            lgb.log_evaluation(period=-1),
        ],
    )
    models.append(model)
    save_path = os.path.join(OUT_DIR, f"model_{i}.txt")
    model.save_model(save_path)
    print(f"done  ({model.num_trees()} trees)")


# STEP 6 — Ensemble inference on test set

print(f"\nRunning ensemble inference on {len(X_test):,} test samples ...")

all_probs = np.stack(
    [m.predict(X_test, num_iteration=m.best_iteration) for m in models],
    axis=0   # shape: (10, n_test)
)

p_mean = all_probs.mean(axis=0)   # ensemble mean P(malware) per sample
p_var  = all_probs.var(axis=0)    # epistemic uncertainty per sample
preds  = (p_mean >= 0.5).astype(int)

acc  = accuracy_score(y_test, preds)
f1   = f1_score(y_test, preds, average='binary', zero_division=0)
auc  = roc_auc_score(y_test, p_mean)
tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
fpr  = fp / max(fp + tn, 1)
prec = tp / max(tp + fp, 1)
rec  = tp / max(tp + fn, 1)

print(f"\n{'='*52}")
print(f"  SIGNATURE ENSEMBLE — TEST RESULTS")
print(f"{'='*52}")
print(f"  Accuracy  : {acc:.4f}")
print(f"  F1 Score  : {f1:.4f}")
print(f"  ROC-AUC   : {auc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  FPR       : {fpr:.4f}")
print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
print(f"{'='*52}\n")


# STEP 7 — Save outputs for DS Fusion (Notebook 3)
#
# sig_probs.npy     shape (N, 2)  float64
#                   col 0 = P(benign),  col 1 = P(malware)
# true_labels.npy   shape (N,)    int32
# sig_metrics.json  all metrics
# model_0.txt ...   10 LightGBM models

sig_probs = np.stack([1.0 - p_mean, p_mean], axis=1).astype(np.float64)

np.save(os.path.join(OUT_DIR, "sig_probs.npy"),   sig_probs)
np.save(os.path.join(OUT_DIR, "true_labels.npy"), y_test.astype(np.int32))

# Quick verify
_v = np.load(os.path.join(OUT_DIR, "sig_probs.npy"))
assert _v.shape[1] == 2
assert np.allclose(_v.sum(axis=1), 1.0)

metrics = dict(
    accuracy=float(acc), f1=float(f1), auc=float(auc),
    precision=float(prec), recall=float(rec), fpr=float(fpr),
    tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    n_train=int(len(X_train)), n_test=int(len(X_test)),
    cutoff=str(CUTOFF.date()),
)
with open(os.path.join(OUT_DIR, "sig_metrics.json"), "w") as mf:
    json.dump(metrics, mf, indent=2)

print("Saved:")
print(f"  sig_probs.npy   → {OUT_DIR}  shape={sig_probs.shape}")
print(f"  true_labels.npy → {OUT_DIR}  shape={y_test.shape}")
print(f"  sig_metrics.json→ {OUT_DIR}")
print(f"  model_0.txt ... model_9.txt → {OUT_DIR}")
