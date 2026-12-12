# Part B, Stage 3: neural-network challenger

PyTorch 2.4.0+cpu. Inputs: the 32 preprocessed features from the Stage 2 pipeline (dense). Training part 7,654 orders (501 cancelled), validation part 1,914 (125 cancelled), stratified, seed 42. The preprocessing was fitted on the training file with no use of the target.

## 17. Architecture

```text
CancelMLP(
  (fc1): Linear(in_features=32, out_features=64, bias=True)
  (bn1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
  (fc2): Linear(in_features=64, out_features=32, bias=True)
  (bn2): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
  (out): Linear(in_features=32, out_features=1, bias=True)
)
```

| Parameter count | Value |
|---|---|
| Formula: (32x64+64) + (64x32+32) + (32x1+1) linear + BatchNorm scale and shift 2x64 + 2x32 | 4,417 |
| sum(p.numel() for p in model.parameters()) | 4,417 |
| Equal | yes (asserted) |

Batch normalisation sits before the ReLU on both hidden layers and the output layer has neither; all linear layers use He initialisation.


## 18 and 19. Loss, optimiser, training loop and early stopping

Loss: `BCEWithLogitsLoss` (sigmoid output with binary cross-entropy) with `pos_weight` = 14.28 (negatives per positive in the training part). Optimiser: Adam, learning rate 1e-3. Mini-batches of 256, shuffled. Each batch runs the five steps in order: `zero_grad`, forward pass, loss, `backward`, `step`. Evaluation runs under `torch.no_grad()` in `eval()` mode. Scheduler: `ReduceLROnPlateau` on validation PR-AUC (halve the learning rate after 3 epochs without improvement). Early stopping: validation PR-AUC, patience 8, at most 60 epochs.

| Epoch | Train loss | Validation PR-AUC | Learning rate (this epoch) |
|---|---|---|---|
| 1 | 1.4082 | 0.1958 | 1.00e-03 |
| 2 | 1.1638 | 0.2549 | 1.00e-03 |
| 3 | 1.0957 | 0.2699 | 1.00e-03 |
| 4 | 1.0650 | 0.2859 | 1.00e-03 |
| 5 | 1.0337 | 0.2898 | 1.00e-03 |
| 6 | 1.0149 | 0.2926 | 1.00e-03 |
| 7 | 0.9940 | 0.2997 | 1.00e-03 |
| 8 | 0.9788 | 0.2935 | 1.00e-03 |
| 9 | 0.9625 | 0.2886 | 1.00e-03 |
| 10 | 0.9510 | 0.2941 | 1.00e-03 |
| 11 | 0.9401 | 0.2941 | 1.00e-03 |
| 12 | 0.9282 | 0.2923 | 5.00e-04 |
| 13 | 0.9182 | 0.2958 | 5.00e-04 |
| 14 | 0.9090 | 0.2910 | 5.00e-04 |
| 15 | 0.9046 | 0.2939 | 5.00e-04 |

The scheduler changed the learning rate 1 time(s) (values used: 1.0e-03, 5.0e-04). **Early stopping triggered at epoch 15**, 8 epochs after the best epoch (7); the best weights were kept.


## 20. Checkpoint

Best weights saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")` (23.7 KB), reloaded into a freshly constructed model; maximum absolute difference of the validation logits = 0.00e+00 (asserted < 1e-6).


## 21. Comparison with the best Stage 2 model (same test set)

Same threshold rule for both: the cost-minimising threshold from a sweep of 0.05 to 0.95. Stage 2 model: threshold 0.10, chosen on training out-of-fold predictions. Network: threshold 0.62, chosen on the validation holdout (only 125 cancelled orders, so this threshold is noisier). Costs are INR per 1,000 orders.

| Model | Threshold | PR-AUC | Recall | Precision | Cost (INR per 1,000) |
|---|---|---|---|---|---|
| Stage 2: (a) Logistic regression, default | 0.10 | 0.3327 | 0.5924 | 0.2153 | 5,336.5 |
| PyTorch MLP | 0.62 | 0.2670 | 0.5096 | 0.1956 | 5,926.0 |

### Recommendation

Serve the Stage 2 model ((a) Logistic regression, default). On the same test set it achieves PR-AUC 0.333 and costs INR 5,337 per 1,000 orders; the network reaches 0.267 and INR 5,926, so it does not clearly beat the simpler model (rule: PR-AUC higher and cost at least 5% lower). The Stage 2 model is also easier to explain to operations, is a few kilobytes, and needs no PyTorch at serving time, so it is cheaper to run, test and monitor. Keep the network as a challenger and revisit it when more data or features are available.

