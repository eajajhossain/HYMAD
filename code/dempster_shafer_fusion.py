
import os, json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, roc_curve)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/kaggle/working/fusion_results"
os.makedirs(OUT_DIR, exist_ok=True)

#  Paths 
GRAPH_DIR    = "/kaggle/working/trained_models/graph_mlp"
SIG_DIR      = "/kaggle/working/trained_models/signature_ensemble"

GRAPH_PROBS  = os.path.join(GRAPH_DIR, "graph_probs.npy")
GRAPH_LABELS = os.path.join(GRAPH_DIR, "graph_labels.npy")
GRAPH_HASHES = os.path.join(GRAPH_DIR, "graph_hashes.npy")   # NEW in v17

BODMAS_META  = None
BODMAS_NPZ   = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        full = os.path.join(root, f)
        if f == "bodmas_metadata.csv" and BODMAS_META is None: BODMAS_META = full
        if f == "bodmas.npz"          and BODMAS_NPZ  is None: BODMAS_NPZ  = full

print(f"graph_probs  : {GRAPH_PROBS}")
print(f"graph_labels : {GRAPH_LABELS}")
print(f"graph_hashes : {GRAPH_HASHES}")
print(f"BODMAS meta  : {BODMAS_META}")
print(f"BODMAS npz   : {BODMAS_NPZ}")

# STEP 0 — Load graph MLP outputs (from NB2 v17)

for path in [GRAPH_PROBS, GRAPH_LABELS, GRAPH_HASHES]:
    assert os.path.exists(path), f"Missing: {path}\nRun graph_module.py first."

graph_probs  = np.load(GRAPH_PROBS).astype(np.float64)
true_labels  = np.load(GRAPH_LABELS).astype(int)
test_hashes  = np.load(GRAPH_HASHES, allow_pickle=True).astype(str)

N = len(true_labels)
assert graph_probs.shape[0] == N == len(test_hashes)

print(f"\nTest set: {N} samples")
print(f"  Benign  (0): {(true_labels==0).sum()}")
print(f"  Malware (1): {(true_labels==1).sum()}")

# STEP 1 — Build REAL sig predictions on the 411 test hashes

print("\n" + "="*65)
print("STEP 1 — Building real sig predictions on 411 test samples")
print("="*65)

# Load BODMAS
assert BODMAS_META is not None, "bodmas_metadata.csv not found in /kaggle/input"
assert BODMAS_NPZ  is not None, "bodmas.npz not found in /kaggle/input"

meta = pd.read_csv(BODMAS_META)
sha_to_row = {sha: idx for idx, sha in enumerate(meta['sha'].astype(str))}

features = np.load(BODMAS_NPZ, allow_pickle=True)
for key in ('X', 'arr_0', 'data', 'features'):
    if key in features:
        X_all = features[key]
        break
if hasattr(X_all, 'toarray'): X_all = X_all.toarray()
X_all = X_all.astype(np.float32)
print(f"BODMAS features: {X_all.shape}")

# Match each of the 411 test hashes against BODMAS
matched_idx  = []   # indices in test_hashes that appear in BODMAS
matched_rows = []   # corresponding row indices in X_all
unmatched_idx = []  # indices that are NOT in BODMAS

for i, h in enumerate(test_hashes):
    row = sha_to_row.get(h)
    if row is not None:
        matched_idx.append(i)
        matched_rows.append(row)
    else:
        unmatched_idx.append(i)

n_matched   = len(matched_idx)
n_unmatched = len(unmatched_idx)
match_rate  = n_matched / N * 100

print(f"\nBODMAS match results:")
print(f"  Matched   : {n_matched}/{N} ({match_rate:.1f}%) — real LGB prediction possible")
print(f"  Unmatched : {n_unmatched}/{N} ({100-match_rate:.1f}%) — DikeDataset/PE-ML, sig abstains")

if n_matched > 0:
    matched_labels   = true_labels[matched_idx]
    matched_ben      = (matched_labels==0).sum()
    matched_mal      = (matched_labels==1).sum()
    unmatched_labels = true_labels[unmatched_idx]
    unmatched_ben    = (unmatched_labels==0).sum()
    unmatched_mal    = (unmatched_labels==1).sum()
    print(f"\n  Matched sample breakdown:")
    print(f"    Benign:  {matched_ben}  Malware: {matched_mal}")
    print(f"  Unmatched sample breakdown:")
    print(f"    Benign:  {unmatched_ben}  Malware: {unmatched_mal}")

# Load the 10 trained LGB models
model_paths = sorted([
    os.path.join(SIG_DIR, f)
    for f in os.listdir(SIG_DIR)
    if f.startswith("model_") and f.endswith(".txt")
])
print(f"\nLoading {len(model_paths)} LGB models...")
lgb_models = [lgb.Booster(model_file=mp) for mp in model_paths]
print("  Done.")

# Build sig_probs array — N samples
sig_probs        = np.full((N, 2), 0.5, dtype=np.float64)   # default = uncertain
sig_known_mask   = np.zeros(N, dtype=bool)                   # True = real LGB pred

if n_matched > 0:
    # Run LGB ensemble on matched samples only
    X_matched = X_all[matched_rows]
    all_p = np.stack(
        [m.predict(X_matched, num_iteration=m.best_iteration) for m in lgb_models],
        axis=0   # (10, n_matched)
    )
    p_mean_matched = all_p.mean(axis=0)

    for i, (test_idx, p_m) in enumerate(zip(matched_idx, p_mean_matched)):
        sig_probs[test_idx, 0] = 1.0 - p_m   # P(benign)
        sig_probs[test_idx, 1] = p_m           # P(malware)
        sig_known_mask[test_idx] = True

print(f"\nsig_probs built:")
print(f"  Real LGB predictions : {sig_known_mask.sum()} samples")
print(f"  Uncertain (p=0.5)    : {(~sig_known_mask).sum()} samples")


# STEP 2 — Evaluate individual classifiers
def evaluate(probs, labels, name):
    preds = probs.argmax(1)
    acc   = accuracy_score(labels, preds)
    f1    = f1_score(labels, preds, average="binary", zero_division=0)
    try:    auc = roc_auc_score(labels, probs[:,1])
    except: auc = 0.0
    tn,fp,fn,tp = confusion_matrix(labels, preds).ravel()
    fpr = fp / max(fp+tn, 1)
    print(f"  {name:30s} | Acc={acc:.4f} F1={f1:.4f} AUC={auc:.4f} FPR={fpr:.4f}")
    return dict(name=name,acc=acc,f1=f1,auc=auc,fpr=fpr,
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

print("\n" + "="*70)
print("INDIVIDUAL CLASSIFIER PERFORMANCE (all 411 samples)")
print("="*70)
sig_metrics_all   = evaluate(sig_probs,   true_labels, "Sig Ensemble (real+abstain)")
graph_metrics_all = evaluate(graph_probs, true_labels, "Graph MLP")

# Also evaluate sig on matched-only subset for transparency
if n_matched > 30:
    print("\nSig Ensemble on BODMAS-matched subset only:")
    sig_matched_probs  = sig_probs[matched_idx]
    matched_true       = true_labels[matched_idx]
    sig_metrics_matched = evaluate(sig_matched_probs, matched_true,
                                   f"Sig Ensemble matched ({n_matched})")


# STEP 3 — Source-aware Dempster-Shafer fusion

def prob_to_mass(p_benign, p_malware, discount):
    m_mal   = p_malware * (1.0 - discount)
    m_ben   = p_benign  * (1.0 - discount)
    m_unc   = np.full(len(p_malware), discount, dtype=np.float64)
    assert np.allclose(m_mal + m_ben + m_unc, 1.0, atol=1e-6)
    return m_mal, m_ben, m_unc

def dempster_combine(m1_mal, m1_ben, m1_unc, m2_mal, m2_ben, m2_unc):
    conj_mal = m1_mal*m2_mal + m1_mal*m2_unc + m1_unc*m2_mal
    conj_ben = m1_ben*m2_ben + m1_ben*m2_unc + m1_unc*m2_ben
    conj_unc = m1_unc * m2_unc
    conflict = m1_mal*m2_ben + m1_ben*m2_mal
    norm = np.where(1.0-conflict < 1e-10, 1e-10, 1.0-conflict)
    return conj_mal/norm, conj_ben/norm, conj_unc/norm, conflict

# Source-aware discount factors
SIG_DISCOUNT_KNOWN   = 0.05   # high trust when real BODMAS features exist
SIG_DISCOUNT_UNKNOWN = 0.45   # near-maximum uncertainty when sig has no data
GRAPH_DISCOUNT       = 0.10
THRESHOLD            = 0.5

# Build per-sample sig discount array
sig_discounts = np.where(sig_known_mask, SIG_DISCOUNT_KNOWN, SIG_DISCOUNT_UNKNOWN)

# Per-sample mass functions for sig (different discount per sample)
sig_m_mal = sig_probs[:,1] * (1.0 - sig_discounts)
sig_m_ben = sig_probs[:,0] * (1.0 - sig_discounts)
sig_m_unc = sig_discounts

# Fixed discount for graph
graph_m_mal, graph_m_ben, graph_m_unc = prob_to_mass(
    graph_probs[:,0], graph_probs[:,1], GRAPH_DISCOUNT)

# Combine
fused_mal, fused_ben, fused_unc, conflict = dempster_combine(
    sig_m_mal, sig_m_ben, sig_m_unc,
    graph_m_mal, graph_m_ben, graph_m_unc)

decisions = np.where(fused_mal >= THRESHOLD, 1,
            np.where(fused_ben >= THRESHOLD, 0, -1))
n_uncertain = (decisions == -1).sum()

print(f"\nFusion config:")
print(f"  δ_sig (BODMAS-matched, {n_matched} samples)  = {SIG_DISCOUNT_KNOWN}")
print(f"  δ_sig (unmatched, {n_unmatched} samples)      = {SIG_DISCOUNT_UNKNOWN}")
print(f"  δ_graph                                       = {GRAPH_DISCOUNT}")
print(f"  τ                                             = {THRESHOLD}")

print(f"\nDempster combination:")
print(f"  Mean conflict K (all)       : {conflict.mean():.4f}")
if n_matched > 0:
    print(f"  Mean conflict K (matched)   : {conflict[matched_idx].mean():.4f}")
    print(f"  Mean conflict K (unmatched) : {conflict[unmatched_idx].mean():.4f}")
print(f"  Uncertain decisions         : {n_uncertain}")

fused_probs = np.stack([fused_ben, fused_mal], axis=1)
print("\n" + "="*70)
print("DS FUSION PERFORMANCE (all 411 samples)")
print("="*70)
fused_metrics_all = evaluate(fused_probs, true_labels, "DS Fusion (source-aware)")

fn_red = (graph_metrics_all['fn'] - fused_metrics_all['fn']) / max(graph_metrics_all['fn'],1)
print(f"\nFN reduction: {graph_metrics_all['fn']} → {fused_metrics_all['fn']} ({100*fn_red:.1f}%)")

# Evaluate on matched subset only
if n_matched > 30:
    print(f"\nDS Fusion on BODMAS-matched subset ({n_matched} samples):")
    fused_probs_matched = fused_probs[matched_idx]
    matched_true = true_labels[matched_idx]
    fused_metrics_matched = evaluate(fused_probs_matched, matched_true,
                                     f"DS Fusion (BODMAS-matched, n={n_matched})")


# STEP 4 — Sensitivity analysis
print("\n" + "="*70)
print("SENSITIVITY ANALYSIS")
print("="*70)
print(f"{'sig_known':>12} {'sig_unk':>10} {'graph':>8} {'F1':>8} {'AUC':>8} {'FPR':>8}")
best_f1, best_config = 0.0, None
sensitivity_rows = []
for sk in [0.02, 0.05, 0.10]:
    for su in [0.30, 0.40, 0.45, 0.49]:
        for gd in [0.05, 0.10, 0.15]:
            sm_mal = sig_probs[:,1] * (1.0 - np.where(sig_known_mask, sk, su))
            sm_ben = sig_probs[:,0] * (1.0 - np.where(sig_known_mask, sk, su))
            sm_unc = np.where(sig_known_mask, sk, su)
            gm, gb, gu = prob_to_mass(graph_probs[:,0], graph_probs[:,1], gd)
            fm, fb, fu, _ = dempster_combine(sm_mal, sm_ben, sm_unc, gm, gb, gu)
            fp_arr = np.stack([fb, fm], axis=1)
            p_ = fp_arr.argmax(1)
            f1_ = f1_score(true_labels, p_, average="binary", zero_division=0)
            try:    auc_ = roc_auc_score(true_labels, fm)
            except: auc_ = 0.0
            tn_,fp_,fn_,tp_ = confusion_matrix(true_labels, p_).ravel()
            fpr_ = fp_ / max(fp_+tn_, 1)
            print(f"  {sk:>10.2f}   {su:>8.2f}   {gd:>6.2f}   {f1_:>7.4f}   {auc_:>7.4f}   {fpr_:>7.4f}")
            sensitivity_rows.append(dict(sig_known=sk,sig_unknown=su,graph=gd,f1=f1_,auc=auc_,fpr=fpr_))
            if f1_ > best_f1:
                best_f1 = f1_
                best_config = (sk, su, gd)
print(f"\nBest: sig_known={best_config[0]}, sig_unknown={best_config[1]}, graph={best_config[2]}, F1={best_f1:.4f}")

# STEP 5 — Plots

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
for probs_arr, label, color in [
    (sig_probs,   f"Sig Ensemble ({n_matched} real + {n_unmatched} abstain)", "steelblue"),
    (graph_probs, "Graph MLP", "seagreen"),
    (fused_probs, "DS Fusion (source-aware)", "crimson"),
]:
    try:
        fpr_r, tpr_r, _ = roc_curve(true_labels, probs_arr[:,1])
        auc_v = roc_auc_score(true_labels, probs_arr[:,1])
        ax.plot(fpr_r, tpr_r, label=f"{label} (AUC={auc_v:.4f})", color=color, lw=2)
    except: pass
ax.plot([0,1],[0,1],"k--",lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves: Source-Aware Fusion")
ax.legend(loc="lower right", fontsize=8); ax.grid(True, alpha=0.3)

ax2 = axes[1]
bins = np.linspace(0,1,40)
ax2.hist(fused_mal[true_labels==1], bins=bins, alpha=0.6, label="m({M})|Malware", color="crimson", density=True)
ax2.hist(fused_mal[true_labels==0], bins=bins, alpha=0.6, label="m({M})|Benign",  color="steelblue", density=True)
ax2.axvline(THRESHOLD, color="black", linestyle="--", label=f"τ={THRESHOLD}")
ax2.set_xlabel("Malware Belief m({M})"); ax2.set_ylabel("Density")
ax2.set_title(f"Belief Distribution (K_mean={conflict.mean():.4f})")
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(f"{OUT_DIR}/ds_fusion_honest.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nPlot saved: {OUT_DIR}/ds_fusion_honest.png")


# STEP 6 — Save all results

results = {
    "method": "source_aware_heterogeneous_fusion",
    "match_analysis": {
        "n_total":            int(N),
        "n_bodmas_matched":   int(n_matched),
        "n_unmatched":        int(n_unmatched),
        "match_rate_pct":     float(match_rate),
    },
    "signature_ensemble_all411": sig_metrics_all,
    "graph_mlp_all411":          graph_metrics_all,
    "ds_fusion_all411":          fused_metrics_all,
    "fusion_config": {
        "sig_discount_known":   SIG_DISCOUNT_KNOWN,
        "sig_discount_unknown": SIG_DISCOUNT_UNKNOWN,
        "graph_discount":       GRAPH_DISCOUNT,
        "threshold":            THRESHOLD,
        "uncertain_samples":    int(n_uncertain),
        "mean_conflict_K_all":  float(conflict.mean()),
    },
    "best_sensitivity": {
        "sig_known": best_config[0],
        "sig_unknown": best_config[1],
        "graph": best_config[2],
        "best_f1": float(best_f1),
    },
    "sensitivity_table": sensitivity_rows,
}

# Add matched-subset results if available
if n_matched > 30:
    results["signature_ensemble_matched"] = sig_metrics_matched
    results["ds_fusion_matched"]          = fused_metrics_matched
    results["fusion_config"]["mean_conflict_K_matched"]   = float(conflict[matched_idx].mean())
    results["fusion_config"]["mean_conflict_K_unmatched"] = float(conflict[unmatched_idx].mean())

with open(f"{OUT_DIR}/fusion_results_honest.json", "w") as mf:
    json.dump(results, mf, indent=2)
print(f"Results saved: {OUT_DIR}/fusion_results_honest.json")

#  Final paper table 
print("\n" + "="*70)
print("PAPER TABLE — Source-Aware Heterogeneous Fusion")
print("="*70)
print(f"  BODMAS match rate: {n_matched}/{N} ({match_rate:.1f}%)")
print(f"{'Method':<35} {'Acc':>7} {'F1':>7} {'AUC':>7} {'FPR':>7}")
print("-"*70)
for m in [sig_metrics_all, graph_metrics_all, fused_metrics_all]:
    print(f"  {m['name']:<33} {m['acc']:>7.4f} {m['f1']:>7.4f} {m['auc']:>7.4f} {m['fpr']:>7.4f}")
print("="*70)
print(f"\nFN: {graph_metrics_all['fn']} → {fused_metrics_all['fn']}  ({100*fn_red:.1f}% reduction)")
print(f"Mean conflict K = {conflict.mean():.4f}")
print(f"\nNote: {n_unmatched} samples ({100-match_rate:.1f}%) are from DikeDataset/PE-ML")
print(f"      and have no BODMAS features. Sig abstains (p=0.5, δ=0.45) for these.")
print(f"      Graph MLP carries the decision for those samples.")