"""Structured checkpoints for every training run (format spec: Checkpoints/README.md).

Layout: Checkpoints/<phase>/<experiment>__<cfg8>/<mode>_<fold>/seed_<s>/
  config.json, metrics.csv, best.pt, last.pt, epoch_XXX.pt (every 5 epochs, newest 3 kept), preds_eval.npz, DONE
"""
import csv
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

CKPT = Path(__file__).resolve().parent / "Checkpoints"
REGISTRY = CKPT / "registry.csv"
FIELDS = ["run_id", "phase", "script", "experiment", "mode", "fold", "seed", "status", "best_epoch",
          "best_val_mF1", "eval_mF1", "eval_acc", "started", "finished", "path"]
PERIODIC_EVERY, KEEP_PERIODIC = 5, 3


def cfg_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None:
        torch.cuda.set_rng_state_all(s["cuda"])


def _atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class RunDir:
    def __init__(self, phase, experiment, cfg, mode, fold, seed, data_files=()):
        self.cfg8 = cfg_hash(cfg)
        self.path = CKPT / phase / f"{experiment}__{self.cfg8}" / f"{mode}_{fold}" / f"seed_{seed}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.meta = {"run_id": f"{phase}/{experiment}__{self.cfg8}/{mode}_{fold}/seed_{seed}", "phase": phase,
                     "script": Path(sys.argv[0]).name, "experiment": experiment, "mode": mode, "fold": fold,
                     "seed": seed, "path": str(self.path)}
        cfg_file = self.path / "config.json"
        if not cfg_file.exists():
            env = {"torch": torch.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "script_sha": file_sha(sys.argv[0]) if Path(sys.argv[0]).exists() else None,
                   "data_sha": {str(f): file_sha(f) for f in data_files}}
            try:
                import timm
                env["timm"] = timm.__version__
            except ImportError:
                pass
            json.dump({"meta": self.meta, "config": cfg, "env": env}, open(cfg_file, "w"), indent=2, default=str)

    @property
    def done(self):
        return (self.path / "DONE").exists()

    def save_last(self, state):
        _atomic_save(state, self.path / "last.pt")

    def save_best(self, state):
        _atomic_save(state, self.path / "best.pt")

    def save_periodic(self, state, epoch):
        if epoch % PERIODIC_EVERY:
            return
        _atomic_save(state, self.path / f"epoch_{epoch:03d}.pt")
        for old in sorted(self.path.glob("epoch_*.pt"))[:-KEEP_PERIODIC]:
            old.unlink()

    def resume(self):
        f = self.path / "last.pt"
        return torch.load(f, map_location="cpu", weights_only=False) if f.exists() else None

    def load_best(self):
        return torch.load(self.path / "best.pt", map_location="cpu", weights_only=False)

    def log_epoch(self, row):
        f = self.path / "metrics.csv"
        new = not f.exists()
        with open(f, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def truncate_log(self, n_epochs):
        """On resume, drop metric rows written after the last saved epoch."""
        f = self.path / "metrics.csv"
        if f.exists():
            lines = f.read_text().splitlines()
            f.write_text("\n".join(lines[:1 + n_epochs]) + "\n")

    def register(self, status, **kw):
        register({**self.meta, "status": status, **kw})

    def finish(self, status, best_epoch, best_val, eval_metrics, **arrays):
        np.savez(self.path / "preds_eval.npz", **arrays)
        (self.path / "last.pt").unlink(missing_ok=True)  # best.pt holds the weights; resume state no longer needed
        (self.path / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        self.register(status, best_epoch=best_epoch, best_val_mF1=round(best_val, 4),
                      eval_mF1=round(eval_metrics.get("macro_f1", float("nan")), 4),
                      eval_acc=round(eval_metrics.get("accuracy", float("nan")), 4),
                      finished=time.strftime("%Y-%m-%d %H:%M:%S"))


def register(row):
    CKPT.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(REGISTRY))) if REGISTRY.exists() else []
    old = next((r for r in rows if r["path"] == row["path"]), None)
    if old is None:
        old = {k: "" for k in FIELDS}
        old["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
        rows.append(old)
    old.update({k: v for k, v in row.items() if k in FIELDS})
    with open(REGISTRY, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def prune(phase, experiment_dir, keep_top=3):
    """Keep periodic snapshots only for the top-k finished runs (by eval macro-F1) of one experiment folder."""
    runs = [p.parent for p in (CKPT / phase / experiment_dir).glob("*/seed_*/DONE")]
    score = {}
    for r in runs:
        row = next((x for x in csv.DictReader(open(REGISTRY)) if x["path"] == str(r)), None)
        score[r] = float(row["eval_mF1"]) if row and row["eval_mF1"] not in ("", "nan") else -1
    for r in sorted(runs, key=score.get, reverse=True)[keep_top:]:
        for f in r.glob("epoch_*.pt"):
            f.unlink()


def clear(run):
    shutil.rmtree(run.path, ignore_errors=True)
