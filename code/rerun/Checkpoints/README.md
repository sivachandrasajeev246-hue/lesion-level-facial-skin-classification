# Checkpoints

Every training run in `code/rerun` (s12, s13, s14) saves here through `ckpt.py`.

```
Checkpoints/
├── README.md
├── registry.csv                     one row per run (see columns below)
└── <phase>/<experiment>__<cfg8>/    phase = p0 | p1 | p2 | final | smoke
    └── <mode>_<fold>/seed_<s>/      mode = cv (eval fold 1–4) | final (eval fold 0 = test)
        ├── config.json              meta + full config + env (torch/timm, script sha, data sha, start time)
        ├── metrics.csv              per epoch: train_loss, val_loss, val_acc, val_mF1, val_wF1,
        │                            val_f1_<class>, lr, epoch_s, peak_gpu_mb
        ├── best.pt                  {"model", "epoch", "val"}: best validation macro-F1 (EMA weights if EMA on)
        ├── last.pt                  full resume state: model, opt, sched, ema, early-stop state, RNG, epoch
        ├── epoch_005.pt …           periodic full state every 5 epochs; newest 3 kept
        ├── preds_eval.npz           probs/preds of best.pt on the eval split (+ val probs, ROI indices)
        └── DONE                     written last. Without it, rerunning the same config resumes from last.pt
```

- **cfg8**: the first 8 hex digits of sha256(sorted config JSON). Any config change gives a new folder, so nothing is overwritten.
- **Validation**: a grouped 10% of the run's own training groups. It is used only for early stopping and best.pt. It never includes the eval fold, and in CV mode never fold 0.
- **Early stopping**: monitors val macro-F1 with patience 5 and min_delta 0.002, then restores best.pt.
- **Cleanup**: `last.pt` is deleted when a run finishes. `ckpt.prune(phase, experiment_dir)` keeps periodic snapshots only for the top-3 runs of an experiment.

## registry.csv columns
run_id, phase, script, experiment, mode, fold, seed, status (running / done / stopped_early / failed),
best_epoch, best_val_mF1, eval_mF1, eval_acc, started, finished, path

## Load a model
```python
import torch
state = torch.load("Checkpoints/<...>/best.pt", map_location="cpu", weights_only=False)
model.load_state_dict(state["model"])   # rebuild the model from config.json first
```
