"""Part B, Stage 3: PyTorch neural-network challenger for cancellation risk.

Run AFTER scripts/partB_cancel.py, from the repository root:   python scripts/partB_neural.py
Uses the fitted preprocessing (build_features + column transformer) of models/cancel_pipeline.joblib.
Writes: reports/partB_neural_challenger.md, models/cancel_mlp.pt

Protocol: 20% of the training set (stratified, seed 42) is held out for validation. Early stopping,
the learning-rate scheduler and the decision threshold all use that validation set; the test set is only
used to report the final comparison.
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import SEED, TARGET_CANCEL
from src.report_utils import Report

T0 = time.time()
COST_FN, COST_FP = 120.0, 15.0
BATCH, MAX_EPOCHS, PATIENCE = 256, 60, 8
CKPT = Path("models/cancel_mlp.pt")
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(1)


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def cost_per_1000(fn: int, fp: int, n: int) -> float:
    return (COST_FN * fn + COST_FP * fp) / n * 1000


def metrics_at(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / (tp + fn) if tp + fn else 0.0,
                cost=cost_per_1000(fn, fp, len(y)), pr_auc=float(average_precision_score(y, proba)), flagged=int(pred.sum()))


# ------------------------------------------------------------------ data: Stage 2 preprocessing, dense arrays
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
y_all, y_test = train[TARGET_CANCEL].to_numpy(), test[TARGET_CANCEL].to_numpy()
X_all, X_test_df = train.drop(columns=[TARGET_CANCEL]), test.drop(columns=[TARGET_CANCEL])
stage2 = joblib.load("models/cancel_pipeline.joblib")
stage2_threshold = json.load(open("models/cancel_threshold.json"))
pre = stage2[:2]                                   # build_features + fitted column transformer (no target used)
A_all = np.asarray(pre.transform(X_all), dtype=np.float32)
A_test = np.asarray(pre.transform(X_test_df), dtype=np.float32)
idx_tr, idx_val = train_test_split(np.arange(len(y_all)), test_size=0.2, stratify=y_all, random_state=SEED)
Xtr, ytr, Xval, yval = A_all[idx_tr], y_all[idx_tr], A_all[idx_val], y_all[idx_val]
n_in = Xtr.shape[1]
pos_weight = float((ytr == 0).sum() / (ytr == 1).sum())

rep = Report("reports/partB_neural_challenger.md", "Part B, Stage 3: neural-network challenger")
rep.add(f"PyTorch {torch.__version__}. Inputs: the {n_in} preprocessed features from the Stage 2 pipeline (dense). "
        f"Training part {len(ytr):,} orders ({int(ytr.sum())} cancelled), validation part {len(yval):,} "
        f"({int(yval.sum())} cancelled), stratified, seed {SEED}. The preprocessing was fitted on the training file with "
        "no use of the target.\n")


# ------------------------------------------------------------------ task 17: architecture
class CancelMLP(nn.Module):
    """n_in -> 64 -> BatchNorm -> ReLU -> 32 -> BatchNorm -> ReLU -> 1 (logit; no BatchNorm or ReLU on the output)."""

    def __init__(self, n_features: int):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_features, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        for layer in (self.fc1, self.fc2, self.out):          # He (Kaiming) initialisation
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)


model = CancelMLP(n_in)
by_formula = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32   # linear layers + BN scale and shift
by_sum = sum(p.numel() for p in model.parameters())
print(f"Parameters by formula: {by_formula:,} | by sum(p.numel()): {by_sum:,}")
assert by_formula == by_sum, "parameter counts differ"
rep.add("## 17. Architecture\n")
rep.add("```text\n" + str(model) + "\n```\n")
rep.table(["Parameter count", "Value"], [
    (f"Formula: ({n_in}x64+64) + (64x32+32) + (32x1+1) linear + BatchNorm scale and shift 2x64 + 2x32", f"{by_formula:,}"),
    ("sum(p.numel() for p in model.parameters())", f"{by_sum:,}"), ("Equal", "yes (asserted)")])
rep.add("Batch normalisation sits before the ReLU on both hidden layers and the output layer has neither; all linear "
        "layers use He initialisation.\n")

# ------------------------------------------------------------------ task 18 and 19: loss, optimiser, loop
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))        # sigmoid + BCE, positives up-weighted
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))),
                    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED))


def predict_logits(m, array):
    m.eval()
    with torch.no_grad():                                                   # evaluation without gradient tracking
        return m(torch.from_numpy(array)).numpy()


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


history, best_pr, best_epoch, best_state, stale, stopped_at = [], -1.0, 0, None, 0, None
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    running = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()              # 1. zero the gradients
        logits = model(xb)                 # 2. forward pass
        loss = criterion(logits, yb)       # 3. loss
        loss.backward()                    # 4. backward pass
        optimizer.step()                   # 5. optimiser step
        running += loss.item() * len(xb)
    val_pr = float(average_precision_score(yval, sigmoid(predict_logits(model, Xval))))
    lr_used = optimizer.param_groups[0]["lr"]                               # learning rate used in this epoch
    history.append((epoch, running / len(ytr), val_pr, lr_used))
    scheduler.step(val_pr)
    if val_pr > best_pr:
        best_pr, best_epoch, stale = val_pr, epoch, 0
        best_state = copy.deepcopy(model.state_dict())
        torch.save(best_state, CKPT)
    else:
        stale += 1
        if stale >= PATIENCE:
            stopped_at = epoch
            break
log(f"training finished at epoch {history[-1][0]}; best epoch {best_epoch}, validation PR-AUC {best_pr:.4f}")

rep.add("\n## 18 and 19. Loss, optimiser, training loop and early stopping\n")
rep.add(f"Loss: `BCEWithLogitsLoss` (sigmoid output with binary cross-entropy) with `pos_weight` = {pos_weight:.2f} "
        "(negatives per positive in the training part). Optimiser: Adam, learning rate 1e-3. Mini-batches of 256, "
        "shuffled. Each batch runs the five steps in order: `zero_grad`, forward pass, loss, `backward`, `step`. "
        "Evaluation runs under `torch.no_grad()` in `eval()` mode. Scheduler: `ReduceLROnPlateau` on validation "
        "PR-AUC (halve the learning rate after 3 epochs without improvement). Early stopping: validation PR-AUC, "
        f"patience {PATIENCE}, at most {MAX_EPOCHS} epochs.\n")
rep.table(["Epoch", "Train loss", "Validation PR-AUC", "Learning rate (this epoch)"],
          [(e, f"{l:.4f}", f"{v:.4f}", f"{lr:.2e}") for e, l, v, lr in history])
lr_changes = sorted({round(h[3], 12) for h in history}, reverse=True)
rep.add(f"The scheduler changed the learning rate {len(lr_changes) - 1} time(s) (values used: "
        f"{', '.join(f'{v:.1e}' for v in lr_changes)}). "
        + (f"**Early stopping triggered at epoch {stopped_at}**, {PATIENCE} epochs after the best epoch ({best_epoch}); the "
           "best weights were kept." if stopped_at else f"Early stopping did not trigger; training ran the full {MAX_EPOCHS} epochs "
                                                          f"and the best epoch was {best_epoch}.") + "\n")

# ------------------------------------------------------------------ task 20: checkpoint
model.load_state_dict(best_state)
val_logits = predict_logits(model, Xval)
fresh = CancelMLP(n_in)
fresh.load_state_dict(torch.load(CKPT, weights_only=True))
max_diff = float(np.abs(predict_logits(fresh, Xval) - val_logits).max())
assert max_diff < 1e-6, f"reloaded logits differ by {max_diff}"
print(f"Checkpoint reload: max |logit difference| = {max_diff:.2e}")
rep.add("\n## 20. Checkpoint\n")
rep.add(f"Best weights saved with `torch.save(model.state_dict(), \"models/cancel_mlp.pt\")` "
        f"({CKPT.stat().st_size / 1e3:.1f} KB), reloaded into a freshly constructed model; maximum absolute difference "
        f"of the validation logits = {max_diff:.2e} (asserted < 1e-6).\n")

# ------------------------------------------------------------------ task 21: comparison on the test set
p_val = sigmoid(val_logits)
thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 2)
nn_sweep = [(t, cost_per_1000(int(((p_val < t) & (yval == 1)).sum()), int(((p_val >= t) & (yval == 0)).sum()), len(yval)))
            for t in thresholds]
nn_t = min(nn_sweep, key=lambda r: r[1])[0]            # threshold chosen on VALIDATION predictions only
p_nn_test = sigmoid(predict_logits(model, A_test))
p_s2_test = stage2.predict_proba(X_test_df)[:, 1]
res_nn, res_s2 = metrics_at(y_test, p_nn_test, nn_t), metrics_at(y_test, p_s2_test, stage2_threshold["threshold"])
s2_name = stage2_threshold["model"]

rep.add("\n## 21. Comparison with the best Stage 2 model (same test set)\n")
rep.add(f"Same threshold rule for both: the cost-minimising threshold from a sweep of 0.05 to 0.95. Stage 2 model: "
        f"threshold {stage2_threshold['threshold']:.2f}, chosen on training out-of-fold predictions. Network: threshold "
        f"{nn_t:.2f}, chosen on the validation holdout (only {int(yval.sum())} cancelled orders, so this threshold is "
        "noisier). Costs are INR per 1,000 orders.\n")
rep.table(["Model", "Threshold", "PR-AUC", "Recall", "Precision", "Cost (INR per 1,000)"], [
    (f"Stage 2: {s2_name}", f"{stage2_threshold['threshold']:.2f}", f"{res_s2['pr_auc']:.4f}", f"{res_s2['recall']:.4f}",
     f"{res_s2['precision']:.4f}", f"{res_s2['cost']:,.1f}"),
    ("PyTorch MLP", f"{nn_t:.2f}", f"{res_nn['pr_auc']:.4f}", f"{res_nn['recall']:.4f}", f"{res_nn['precision']:.4f}",
     f"{res_nn['cost']:,.1f}")])

nn_wins = res_nn["pr_auc"] > res_s2["pr_auc"] and res_nn["cost"] < 0.95 * res_s2["cost"]
if nn_wins:
    reco = (f"Serve the neural network. On the same test set it ranks cancellations better (PR-AUC {res_nn['pr_auc']:.3f} "
            f"versus {res_s2['pr_auc']:.3f}) and costs INR {res_nn['cost']:,.0f} per 1,000 orders against "
            f"{res_s2['cost']:,.0f}, a saving of more than 5%. The price is interpretability: the {s2_name} can be "
            "explained to operations directly, while the network needs SHAP-style tooling, a PyTorch runtime and more "
            "monitoring. Adopt it only if that saving justifies the extra serving and maintenance cost, and keep the "
            "simpler model as the fallback.")
else:
    reco = (f"Serve the Stage 2 model ({s2_name}). On the same test set it achieves PR-AUC {res_s2['pr_auc']:.3f} and costs "
            f"INR {res_s2['cost']:,.0f} per 1,000 orders; the network reaches {res_nn['pr_auc']:.3f} and "
            f"INR {res_nn['cost']:,.0f}, so it does not clearly beat the simpler model (rule: PR-AUC higher and cost "
            "at least 5% lower). The Stage 2 model is also easier to explain to operations, is a few kilobytes, "
            "and needs no PyTorch at serving time, so it is cheaper to run, test and monitor. Keep the network as a "
            "challenger and revisit it when more data or features are available.")
assert len(reco.split()) <= 150, f"recommendation has {len(reco.split())} words"
rep.add("### Recommendation\n")
rep.add(reco + "\n")
print(f"MLP: PR-AUC {res_nn['pr_auc']:.4f}, cost {res_nn['cost']:,.1f} | Stage 2: PR-AUC {res_s2['pr_auc']:.4f}, cost {res_s2['cost']:,.1f}")
print(f"Recommendation ({len(reco.split())} words): {'neural network' if nn_wins else 'Stage 2 model'}")
log("Stage 3 complete")