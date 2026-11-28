"""Shared training utilities: speed setup, grouped validation split, early stopping, EMA,
prefetching GPU batches, GPU augmentation, long-tail losses and a resumable epoch loop
that writes structured checkpoints through ckpt.RunDir.
"""
import math
import queue
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

from ckpt import rng_state, set_rng_state
from common import NUM_CLASSES, set_seed
from s04_models import metrics

DEV = "cuda"
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def setup(seed):
    set_seed(seed)
    torch.backends.cudnn.deterministic = False  # set_seed turns this on; ~10x slower backward (C5)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ---------------------------------------------------------------- splits
def dev_split(df, mode, fold, seed):
    """Return train / val / eval boolean masks.

    cv:    eval = training fold `fold` (1-4); train+val = the other training folds. Fold 0 never used.
    final: eval = fold 0 (test); train+val = folds 1-4.
    val is a grouped 10% of the train+val groups, used only for early stopping / best.pt.
    """
    f = df["fold"].values
    if mode == "cv":
        assert fold in (1, 2, 3, 4), "CV folds are 1-4; fold 0 is the test set"
        ev, pool = f == fold, (f != fold) & (f != 0)
    elif mode == "final":
        ev, pool = f == 0, f != 0
    else:
        raise ValueError(mode)
    idx = np.flatnonzero(pool)
    sgk = StratifiedGroupKFold(10, shuffle=True, random_state=seed)
    _, v = next(sgk.split(idx, df["class"].values[idx], df["group"].values[idx]))
    val = np.zeros(len(df), bool)
    val[idx[v]] = True
    tr = pool & ~val
    assert not (set(df.group[tr]) & set(df.group[ev])) and not (set(df.group[val]) & set(df.group[ev]))
    if mode == "cv":
        assert not (f[tr] == 0).any() and not (f[val] == 0).any() and not (f[ev] == 0).any()
    return tr, val, ev


def group_weights(df, mask):
    """1 / (#ROIs of the same source group in the training set), normalised to mean 1."""
    g = df["group"].values[mask]
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    return w / w.mean()


# ---------------------------------------------------------------- early stopping / EMA
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.002):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_epoch, self.bad = -math.inf, -1, 0

    def step(self, value, epoch):
        if value > self.best + self.min_delta:
            self.best, self.best_epoch, self.bad = value, epoch, 0
            return True
        self.bad += 1
        return False

    @property
    def stop(self):
        return self.bad >= self.patience

    def state_dict(self):
        return dict(self.__dict__)

    def load_state_dict(self, s):
        self.__dict__.update(s)


class EMA:
    def __init__(self, model, decay=0.999):
        import copy
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(m.detach(), alpha=1 - self.decay)
            else:
                e.copy_(m)

    def state_dict(self):
        return self.module.state_dict()

    def load_state_dict(self, s):
        self.module.load_state_dict(s)


# ---------------------------------------------------------------- data
class Batches:
    """Yields (sorted index array, [uint8 CUDA tensors NHWC...]) from memmapped arrays, prefetched in a thread."""

    def __init__(self, arrays, idx, batch, shuffle, seed=0, epoch=0, drop_last=False):
        self.arrays, self.batch = arrays, batch
        order = np.random.RandomState(seed * 1000 + epoch).permutation(idx) if shuffle else np.asarray(idx)
        n = len(order) // batch if drop_last else math.ceil(len(order) / batch)
        self.chunks = [np.sort(order[i * batch:(i + 1) * batch]) for i in range(n)]

    def __len__(self):
        return len(self.chunks)

    def __iter__(self):
        q = queue.Queue(maxsize=3)

        def work():
            for b in self.chunks:
                q.put((b, [torch.from_numpy(np.ascontiguousarray(a[b])).pin_memory() for a in self.arrays]))
            q.put(None)

        threading.Thread(target=work, daemon=True).start()
        while (item := q.get()) is not None:
            b, ts = item
            yield b, [t.to(DEV, non_blocking=True) for t in ts]


def to_float(x_uint8, mean=None, std=None):
    """NHWC uint8 -> NCHW float (contiguous: permute alone hits a slow cuDNN path, C5)."""
    x = x_uint8.permute(0, 3, 1, 2).contiguous().float() / 255
    if mean is not None:
        x = (x - mean) / std
    return x


def gpu_augment(x, rot=15, scale=(0.9, 1.1), flip=True):
    """Same random flip / rotation / scale for every channel of x (N,C,H,W); no colour changes."""
    n = len(x)
    ang = (torch.rand(n, device=x.device) * 2 - 1) * math.radians(rot)
    s = torch.empty(n, device=x.device).uniform_(*scale)
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack([torch.stack([cos, -sin, torch.zeros_like(cos)], 1),
                         torch.stack([sin, cos, torch.zeros_like(cos)], 1)], 1)
    if flip:
        theta[:, 0, :] *= torch.where(torch.rand(n, 1, device=x.device) < 0.5, -1.0, 1.0)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def colour_params(n, device, bright=0.15, wb=0.08, gamma=0.1):
    """Per-sample brightness gain, white-balance gains (mean 1) and gamma, drawn once per photo crop."""
    u = lambda *s: torch.rand(*s, device=device) * 2 - 1
    g = 1 + bright * u(n, 1, 1, 1)
    w = 1 + wb * u(n, 3, 1, 1)
    w = w / w.mean(1, keepdim=True)
    return g * w, torch.exp(gamma * u(n, 1, 1, 1))


def colour_jitter(x, params):
    """x: NCHW float in [0, 1] (RGB only); the same params can be applied to a second crop of the same lesion."""
    gain, gam = params
    return (x * gain).clamp(0, 1).pow(gam)


# ---------------------------------------------------------------- losses
class LongTailLoss(nn.Module):
    """ce | wce | la (logit-adjusted CE, Menon et al. 2021) | ldam_drw (Cao et al. 2019)."""

    def __init__(self, kind, class_counts, epochs, tau=1.0, ldam_max_m=0.5, ldam_s=30, smoothing=0.0):
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32)
        self.kind, self.epochs, self.smoothing = kind, epochs, smoothing
        self.register_buffer("log_prior", torch.log(counts / counts.sum()) * tau)
        self.register_buffer("w_bal", counts.sum() / (len(counts) * counts))
        m = 1.0 / counts ** 0.25
        self.register_buffer("margins", m * (ldam_max_m / m.max()))
        beta = 0.9999
        eff = (1 - beta) / (1 - beta ** counts)
        self.register_buffer("w_drw", eff / eff.sum() * len(counts))
        self.s, self.epoch = ldam_s, 0

    def forward(self, logits, y, sample_w=None):
        logits = logits.float()
        w = None
        if self.kind == "la":
            logits = logits + self.log_prior
        elif self.kind == "wce":
            w = self.w_bal
        elif self.kind == "ldam_drw":
            logits = self.s * (logits - F.one_hot(y, NUM_CLASSES) * self.margins)
            w = self.w_drw if self.epoch >= int(0.6 * self.epochs) else None
        loss = F.cross_entropy(logits, y, weight=w, reduction="none", label_smoothing=self.smoothing)
        if sample_w is not None:
            loss = loss * sample_w
        return loss.mean()


# ---------------------------------------------------------------- loop
def fit(run, model, opt, sched, train_epoch, evaluate, max_epochs, patience=5, min_delta=0.002, ema=None,
        loss_fn=None):
    """Resumable epoch loop. train_epoch(epoch) -> mean loss; evaluate(model, split) -> (metrics, probs).

    Saves last.pt every epoch, epoch_XXX.pt every 5 epochs, best.pt on val macro-F1 improvement.
    Returns (status, best_epoch, best_val_mF1) and leaves the best weights loaded in `model`.
    """
    es = EarlyStopping(patience, min_delta)
    start = 0
    state = run.resume()
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if sched is not None and state.get("sched"):
            sched.load_state_dict(state["sched"])
        if ema is not None and state.get("ema"):
            ema.load_state_dict(state["ema"])
        es.load_state_dict(state["es"])
        set_rng_state(state["rng"])
        start = state["epoch"]
        run.truncate_log(start)
        print(f"    resumed from epoch {start}", flush=True)
    run.register("running")
    status = "done"
    for ep in range(start, max_epochs):
        if es.stop:
            break
        if loss_fn is not None:
            loss_fn.epoch = ep
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        tr_loss = train_epoch(ep)
        if not math.isfinite(tr_loss):
            run.register("failed")
            return "failed", es.best_epoch, es.best
        if sched is not None:
            sched.step()
        eval_model = ema.module if ema is not None else model
        vm, _ = evaluate(eval_model, "val")
        if es.step(vm["macro_f1"], ep + 1):
            run.save_best({"model": eval_model.state_dict(), "epoch": ep + 1, "val": vm})
        row = {"epoch": ep + 1, "train_loss": round(tr_loss, 5), "val_loss": round(vm.get("loss", float("nan")), 5),
               "val_acc": round(vm["accuracy"], 4), "val_mF1": round(vm["macro_f1"], 4),
               "val_wF1": round(vm["weighted_f1"], 4),
               **{k.replace("f1_", "val_f1_"): round(v, 4) for k, v in vm.items() if k.startswith("f1_")},
               "lr": opt.param_groups[0]["lr"], "epoch_s": round(time.time() - t0, 1),
               "peak_gpu_mb": int(torch.cuda.max_memory_allocated() / 2**20)}
        run.log_epoch(row)
        full = {"model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict() if sched is not None else None,
                "ema": ema.state_dict() if ema is not None else None, "es": es.state_dict(),
                "rng": rng_state(), "epoch": ep + 1}
        run.save_periodic(full, ep + 1)
        run.save_last(full)
        print(f"    epoch {ep + 1}/{max_epochs} loss {tr_loss:.4f} val mF1 {vm['macro_f1']:.4f} "
              f"({row['epoch_s']}s){' *' if es.best_epoch == ep + 1 else ''}", flush=True)
    if es.stop:
        status = "stopped_early"
    best = run.load_best()
    (ema.module if ema is not None else model).load_state_dict(best["model"])
    return status, es.best_epoch, es.best


@torch.no_grad()
def predict(model, batches, forward, tta=False):
    """forward(model, idx, tensors, flip) -> logits. Returns softmax probabilities in batch order."""
    model.eval()
    out = []
    for b, ts in batches:
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            p = forward(model, b, ts, False).float().softmax(1)
            if tta:
                p = (p + forward(model, b, ts, True).float().softmax(1)) / 2
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def eval_metrics(y, probs, bias=None):
    logp = np.log(probs + 1e-9) + (0 if bias is None else bias)
    m = metrics(y, logp.argmax(1))
    m["loss"] = float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-9)))
    return m
