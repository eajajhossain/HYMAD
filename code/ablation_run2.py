# ABLATION RUN 2 — mean_max (μ+max, 128-dim)

!pip install torch-scatter -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
!pip install torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
!pip install torch-geometric

import os, gc, time, json
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix)

try:
    import psutil
    def ram_gb(): return psutil.Process(os.getpid()).memory_info().rss / 1e9
except ImportError:
    def ram_gb(): return 0.0

try:
    from torch_geometric.data import Data as PyGData
except ImportError:
    raise SystemExit(
        "torch_geometric not found.\n"
        "Notebook sidebar → Add-ons → Custom packages\n"
        "Search: torch_geometric → Add → restart session"
    )

#  Fixed config 
ABLATION_MODE = "mean_max"    #  DO NOT CHANGE THIS
OUT_DIR       = f"/kaggle/working/ablation_{ABLATION_MODE}"
RAM_LIMIT_GB  = 12.0
BATCH_SIZE    = 256
NUM_EPOCHS    = 30
PATIENCE      = 6
LR            = 1e-3
HIDDEN        = 128
DROPOUT       = 0.4
NUM_WORKERS   = 2
RANDOM_STATE  = 42            # same as all other runs

os.makedirs(OUT_DIR, exist_ok=True)

print(f"{'='*55}")
print(f"  ABLATION RUN 2: mean_max (μ+max, 128-dim)")
print(f"  This fills TABLE 8 ROW 2 in the paper")
print(f"{'='*55}\n")

#  GPU 
device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = device.type == "cuda"
if USE_CUDA:
    torch.zeros(8, device=device).sum()
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}  PyTorch: {torch.__version__}\n")


# STEP 1 — Scan input

pt_files_found, csv_files_found = [], []
for root, dirs, files in os.walk("/kaggle/input"):
    dirs.sort()
    for f in files:
        full = os.path.join(root, f)
        if f.endswith(".pt"):  pt_files_found.append(full)
        if f.endswith(".csv"): csv_files_found.append(full)

print(f"Total .pt : {len(pt_files_found)}")
print(f"Total .csv: {len(csv_files_found)}")
if not pt_files_found:  raise RuntimeError("No .pt files")
if not csv_files_found: raise RuntimeError("No .csv files")


# STEP 2 — Find ebd_map.csv

df = None
for p in csv_files_found:
    try:
        tmp = pd.read_csv(p)
        if "hash" in tmp.columns and "label" in tmp.columns:
            df, CSV_PATH = tmp, p; break
    except Exception: continue

if df is None: raise RuntimeError("No CSV with hash+label columns")
print(f"\nCSV: {CSV_PATH}  ({len(df)} rows)")
print(df["label"].value_counts().to_string()); print()


# STEP 3 — Index .pt files

hash_to_path = {os.path.splitext(os.path.basename(p))[0]: p for p in pt_files_found}
samples = []
for _, row in df.iterrows():
    h, label = str(row["hash"]), int(row["label"])
    path = hash_to_path.get(h)
    if path:
        samples.append((h, label, path, False))
    elif label == 0:
        samples.append((h, label, None, True))

n_zero = sum(1 for s in samples if s[3])
print(f"Benign: {sum(1 for s in samples if s[1]==0)}  ({n_zero} zero-vec)")
print(f"Malware: {sum(1 for s in samples if s[1]==1)}\n")


# Helpers

def safe_load(path):
    try: return torch.load(path, map_location="cpu", weights_only=False)
    except: return None

def extract_embedding(data):
    """
    ABLATION mean_max: returns [μ ‖ max] → 128-dim
    (adds max over nodes, but NO std/sigma pooling)
    """
    x = None
    if isinstance(data, PyGData):
        for attr in ("x", "node_attr", "node_features"):
            val = getattr(data, attr, None)
            if val is not None: x = val.float(); break
    elif isinstance(data, dict):
        for k in ("x", "node_features", "features", "embeddings", "node_attr"):
            if k in data and data[k] is not None:
                x = torch.as_tensor(data[k]).float(); break
    elif isinstance(data, torch.Tensor):
        x = data.float()
    if x is None or x.numel() == 0: return None
    x = x.cpu()
    if x.dim() == 1: return x

    #  mean + max: NO std/sigma 
    return torch.cat([
        x.mean(0),          # μ  shape (64,)
        x.max(0).values,    # max shape (64,)
    ]).detach()             # total: 128-dim


# STEP 4 — Infer emb_dim

emb_dim = None
for h, _, p, iz in samples:
    if iz or p is None: continue
    data = safe_load(p)
    if data is None: continue
    emb = extract_embedding(data)
    if emb is not None:
        emb_dim = emb.shape[0]
        print(f"emb_dim = {emb_dim}  (mean_max: 2 x {emb_dim//2} node features)\n")
        break
if emb_dim is None: raise RuntimeError("Cannot infer emb_dim")


# STEP 5 — Cache

cache, skipped = {}, 0
print(f"Caching (RAM limit = {RAM_LIMIT_GB} GB) ...")
for h, label, p, iz in tqdm(samples, desc="Caching", ncols=70):
    if ram_gb() > RAM_LIMIT_GB: break
    if iz or p is None: cache[h] = (torch.zeros(emb_dim), label); continue
    data = safe_load(p)
    emb  = extract_embedding(data) if data is not None else None
    if emb is None: skipped += 1; continue
    cache[h] = (emb.detach(), label); del data
gc.collect()
samples_ok = [(h,l,p,z) for h,l,p,z in samples
              if h in cache or (p is not None and os.path.exists(p))]
print(f"Cached {len(cache)} | skipped {skipped} | usable {len(samples_ok)}\n")


# STEP 6 — Split (SAME seed=42)

labs = [s[1] for s in samples_ok]
train_s, temp = train_test_split(samples_ok, test_size=0.3,
                                  stratify=labs, random_state=RANDOM_STATE)
val_s, test_s = train_test_split(temp, test_size=0.5,
                                  stratify=[s[1] for s in temp],
                                  random_state=RANDOM_STATE)
n_ben_tr = sum(1 for s in train_s if s[1]==0)
n_mal_tr = sum(1 for s in train_s if s[1]==1)
w_ben = len(train_s) / (2 * max(n_ben_tr, 1))
w_mal = len(train_s) / (2 * max(n_mal_tr, 1))
print(f"Train {len(train_s)}  Val {len(val_s)}  Test {len(test_s)}")
print(f"Weights — benign: {w_ben:.3f}  malware: {w_mal:.3f}\n")


# STEP 7 — DataLoaders

class GraphEmbDataset(Dataset):
    def __init__(self, samples, cache, dim):
        self.samples, self.cache, self.dim = samples, cache, dim
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        h, label, p, iz = self.samples[i]
        if h in self.cache: emb, _ = self.cache[h]
        elif iz or p is None: emb = torch.zeros(self.dim)
        else:
            data = safe_load(p)
            emb  = extract_embedding(data) if data is not None else None
            if emb is None: emb = torch.zeros(self.dim)
        return emb.float().detach(), torch.tensor(label, dtype=torch.long)

sw      = torch.tensor([w_ben if s[1]==0 else w_mal for s in train_s])
sampler = WeightedRandomSampler(sw, len(train_s), replacement=True)
kw      = dict(num_workers=NUM_WORKERS, pin_memory=USE_CUDA,
               persistent_workers=NUM_WORKERS > 0)
train_loader = DataLoader(GraphEmbDataset(train_s, cache, emb_dim),
                          BATCH_SIZE, sampler=sampler, **kw)
val_loader   = DataLoader(GraphEmbDataset(val_s,   cache, emb_dim),
                          BATCH_SIZE, shuffle=False, **kw)
test_loader  = DataLoader(GraphEmbDataset(test_s,  cache, emb_dim),
                          BATCH_SIZE, shuffle=False, **kw)


# STEP 8 — Model

class ResBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim*2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim*2, dim), nn.GELU())
    def forward(self, x): return x + self.net(x)

class GraphMLP(nn.Module):
    def __init__(self, in_dim, hidden=HIDDEN, nc=2, dropout=DROPOUT):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU())
        self.r1   = ResBlock(hidden, dropout)
        self.r2   = ResBlock(hidden, dropout)
        self.head = nn.Sequential(
            nn.Dropout(dropout*0.5),
            nn.Linear(hidden, hidden//2), nn.GELU(),
            nn.Linear(hidden//2, nc))
    def forward(self, x): return self.head(self.r2(self.r1(self.stem(x))))

model     = GraphMLP(emb_dim).to(device)
cw_t      = torch.tensor([w_ben, w_mal], dtype=torch.float, device=device)
criterion = nn.CrossEntropyLoss(weight=cw_t)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model: GraphMLP | Params: {n_params:,} | emb_dim: {emb_dim} | Device: {device}\n")


# STEP 9 — Train

best_f1, patience_cnt = 0.0, 0
print("="*65)
print(f"{'Ep':>3} | {'Loss':>8} | {'ValAcc':>7} | {'ValF1':>7} | {'AUC':>6} | {'s':>5}")
print("="*65)

for epoch in range(1, NUM_EPOCHS+1):
    model.train()
    running_loss, n_steps = 0.0, 0
    t0 = time.time()
    for xb, yb in train_loader:
        xb, yb = xb.to(device, non_blocking=USE_CUDA), yb.to(device, non_blocking=USE_CUDA)
        optimizer.zero_grad()
        out  = model(xb); loss = criterion(out, yb)
        if not torch.isfinite(loss): continue
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += loss.item(); n_steps += 1
    scheduler.step()

    model.eval(); preds, labels, probs = [], [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            out = model(xb.to(device, non_blocking=USE_CUDA))
            probs.extend(torch.softmax(out,1)[:,1].cpu().tolist())
            preds.extend(out.argmax(1).cpu().tolist())
            labels.extend(yb.tolist())
    va   = accuracy_score(labels, preds)
    vf   = f1_score(labels, preds, average="binary", zero_division=0)
    try:    vauc = roc_auc_score(labels, probs)
    except: vauc = 0.0
    is_best = vf > best_f1
    print(f"{epoch:>3} | {running_loss/max(n_steps,1):>8.4f} | {va:>7.4f} | {vf:>7.4f} | {vauc:>6.4f} | {time.time()-t0:>4.0f}s" + (" <- best" if is_best else ""))
    if is_best:
        best_f1 = vf; patience_cnt = 0
        torch.save(model.state_dict(), f"{OUT_DIR}/graph_mlp_mean_max.pt")
    else:
        patience_cnt += 1
        if patience_cnt >= PATIENCE: print(f"Early stop at epoch {epoch}."); break
    if USE_CUDA: torch.cuda.empty_cache()
print("="*65)


# STEP 10 — Test

model.load_state_dict(torch.load(f"{OUT_DIR}/graph_mlp_mean_max.pt", map_location=device))
model.eval(); preds, labels, probs = [], [], []
with torch.no_grad():
    for xb, yb in test_loader:
        out = model(xb.to(device, non_blocking=USE_CUDA))
        probs.extend(torch.softmax(out,1)[:,1].cpu().tolist())
        preds.extend(out.argmax(1).cpu().tolist())
        labels.extend(yb.tolist())

acc  = accuracy_score(labels, preds)
f1   = f1_score(labels, preds, average="binary", zero_division=0)
try:    auc = roc_auc_score(labels, probs)
except: auc = 0.0
tn,fp,fn,tp = confusion_matrix(labels, preds).ravel()
fpr = fp / max(fp+tn, 1)
prec = tp / max(tp+fp, 1)

print(f"\n{'='*55}")
print(f"  ABLATION [mean_max] — TABLE 8 ROW 2")
print(f"{'='*55}")
print(f"  Pooling   : μ+max  (128-dim, NO σ)")
print(f"  Accuracy  : {acc:.4f}")
print(f"  F1 Score  : {f1:.4f}")
print(f"  ROC-AUC   : {auc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  FPR       : {fpr:.4f}")
print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
print(f"{'='*55}")
print()
print(f"COPY THIS INTO TABLE 8 ROW 2:")
print(f"  μ+max   & 128 & {acc:.4f} & {f1:.4f} & {auc:.4f} & {fpr:.4f} \\\\")
if n_zero > 0:
    print(f"Note: {n_zero} benign samples used zero-vector placeholders.")

metrics = dict(
    ablation_mode=ABLATION_MODE, emb_dim=emb_dim,
    accuracy=acc, f1=f1, auc=auc, precision=prec,
    fpr=fpr, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)
)
with open(f"{OUT_DIR}/ablation_mean_max_metrics.json", "w") as mf:
    json.dump(metrics, mf, indent=2)
print(f"\nMetrics → {OUT_DIR}/ablation_mean_max_metrics.json")
