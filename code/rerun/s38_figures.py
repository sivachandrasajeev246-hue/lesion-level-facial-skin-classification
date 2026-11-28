"""Step 38: journal figures for the revised paper, one finding per figure, one shared style.

Reads only saved results (plus saved test-fold predictions for the confusion matrix and the paired with/without-
features bootstraps); no training. Writes PNG (300 dpi) and PDF (editable text) to Doc/paper/figures/.

  python s38_figures.py        -> fig1..fig8 .png/.pdf

Colour code, the same in every figure (palette slots 1-3 + neutrals; a marker shape repeats each colour cue):
  blue circle   = model WITH handcrafted features      orange square = same model WITHOUT them
  aqua diamond  = photo-context model                   grays         = baselines / other references
Filled marker = mean over seeds; hollow = seed ensemble (Fig. 2) or CI includes 0 (forest plots).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import CLASSES, ROOT, SEEDS
from s04_models import RES, cluster_bootstrap

FIG = ROOT / "Doc" / "paper" / "figures"
EXT = ROOT / "external" / "results"

# ---------------------------------------------------------------- shared style
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LIGHT = "#d9d8d2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                    "#256abf", "#184f95", "#0d366b"])
CLASS_NAME = {"acne": "Acne", "blackhead": "Blackhead", "darkspot": "Dark spot", "freckle": "Freckle",
              "nodules": "Nodules", "skinredness": "Skin redness"}
W2 = 7.2  # double journal column, inches


def setup():
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "font.weight": "bold",
        "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": INK2, "axes.linewidth": 0.7, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 5, "errorbar.capsize": 2,
        "savefig.facecolor": "white", "figure.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def head(ax, letter, title="", x=0.0, y=1.04):
    """Panel letter + panel title on one baseline, starting at axes-fraction x (negative = over the y labels)."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
    if title:
        ax.annotate(title, xy=(x, y), xycoords="axes fraction", xytext=(12, 0), textcoords="offset points",
                    fontsize=8.5, fontweight="bold", ha="left", va="bottom")


def save(fig, name):
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04, **kw)
    plt.close(fig)
    print("  wrote", name)


def fmt(v):
    return f"{v:+.3f}".replace("-", "−")


def forest(ax, rows, xlabel, value_text=True):
    """rows: list of (label, delta, lo, hi, color, marker); filled marker if the CI excludes 0."""
    ys = np.arange(len(rows))[::-1]
    for y, (_, d, lo, hi, c, m) in zip(ys, rows):
        sig = lo > 0 or hi < 0
        ax.plot([lo, hi], [y, y], color=c, lw=1.4, solid_capstyle="round")
        ax.plot(d, y, m, ms=5.5, mec=c, mfc=c if sig else "white", mew=1.4, zorder=3)
        if value_text:
            ax.text(1.02, y, f"{fmt(d)} [{fmt(lo)}, {fmt(hi)}]", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=6.8, color=INK if sig else INK2)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def dots_frame(ax):
    grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


# ---------------------------------------------------------------- data helpers
S22 = pd.read_csv(RES / "final_v2_models.csv")
S34 = pd.read_csv(RES / "test_backbones_models.csv")
SIG22 = json.load(open(RES / "final_v2_significance.json"))
SIG34 = json.load(open(RES / "test_backbones_significance.json"))
POST = json.load(open(RES / "posthoc_context.json"))
MAIN22 = "Improved MobileNetV2 (main): FT, dual crop + core features + LA + group-w + colour aug"
NOHC22 = "Ablation: improved MobileNetV2 without handcrafted features"
CTX22 = "Context ensemble (set transformer; DINOv2-S+SoG, ConvNeXt-T, DINOv2-S 3-layer)"
CROP22 = "Crop-only ensemble (frozen DINOv2-S / DINOv2-S+ConvNeXt-T MLP)"
FROZEN, A1, TWEAKED = "Paper model, frozen (Full)", "Paper model, frozen CNN-only (A1)", "Paper model + T1-T5"
MAIN34 = "Improved MobileNetV2 (main, s22)"
BB = [("EfficientNet-B0", "effb0"), ("ConvNeXt-T", "convnext"), ("Swin-T", "swin"), ("DINOv2-S", "dinov2")]

# (display label, source table, source name, colour, marker); order = top to bottom in the dot plots
MODELS = [
    ("Frozen MobileNetV2 (CNN only)", S22, A1, MUTED, "s"),
    ("Frozen MobileNetV2 + GWO–PSO", S22, FROZEN, MUTED, "o"),
    ("Tuned MobileNetV2 + GWO–PSO", S22, TWEAKED, INK2, "o"),
    ("Improved MobileNetV2", S22, MAIN22, BLUE, "o"),
    ("Improved MobileNetV2, no features", S22, NOHC22, ORANGE, "s"),
] + [m for n, _ in BB for m in ((f"{n} + features", S34, f"{n} + features", BLUE, "o"),
                                 (f"{n}, no features", S34, f"{n}, no features", ORANGE, "s"))] + [
    ("Crop-only ensemble (frozen)", S22, CROP22, INK2, "D"),
    ("Context ensemble", S22, CTX22, AQUA, "D"),
]
GROUPS = [("Baselines", 0, 3), ("MobileNetV2,\nour recipe", 3, 5), ("Stronger\nbackbones,\nour recipe", 5, 13),
          ("Frozen-embedding\nensembles", 13, 15)]


def row(table, name, ens=False):
    if ens:
        t = table[table.model.str.startswith(name) & table.model.str.contains("ensemble]", regex=False)]
    else:
        t = table[(table.model == name) & ~table.model.str.contains("ensemble]", regex=False)]
    return t.iloc[0] if len(t) else None


def positions():
    """y positions top to bottom with a gap between groups."""
    ys, y = [], 0.0
    for _, a, b in GROUPS:
        for _ in range(a, b):
            ys.append(y)
            y -= 1
        y -= 0.7
    return np.array(ys)


def test_split():
    from s22_final_v2 import data_v2
    D = data_v2()
    return D, D.y[D.te], D.df.loc[D.te, "group"].values, np.flatnonzero(D.te)


def member_probs(member, seeds, te_idx):
    from s14_final import member_dir
    zs = [np.load(member_dir(member) / "final_0" / f"seed_{s}" / "preds_eval.npz") for s in seeds]
    assert all(np.array_equal(z["eval_idx"], te_idx) for z in zs)
    return np.stack([z["eval_probs"] for z in zs])


def sig_row(label, d, color, marker, flip=False):
    v = [d["delta_macro_f1"], d["ci95_low"], d["ci95_high"]]
    if flip:
        v = [-v[0], -v[2], -v[1]]
    return (label, *v, color, marker)


# ---------------------------------------------------------------- figures
def fig1_leakage():
    P = pd.read_csv(RES / "protocol.csv").set_index("experiment")
    N = pd.read_csv(RES / "screen_nested.csv").set_index("config")
    protos = [("full image | random ROI split", "Full image\nrandom"),
              ("ROI crop | random ROI split", "Crop\nrandom"),
              ("full image | grouped split", "Full image\nby photo"),
              ("ROI crop | grouped split", "Crop\nby photo\n(this work)")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw={"width_ratios": [1.65, 1], "wspace": 0.95})
    x = np.arange(len(protos))
    for off, kind, c, lab in ((-0.19, "CNN only", ORANGE, "CNN only"), (0.19, "+ GWO-PSO", BLUE, "+ GWO–PSO features")):
        v = [P.loc[f"{p} | {kind}", "macro_f1"] for p, _ in protos]
        e = [P.loc[f"{p} | {kind}", "macro_f1_std"] for p, _ in protos]
        a.bar(x + off, v, 0.36, color=c, label=lab, yerr=e, error_kw={"lw": 0.8, "ecolor": INK})
        for xi, vi in zip(x + off, v):
            a.text(xi, vi + 0.025, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.5)
    hi, lo = P.loc[f"{protos[0][0]} | + GWO-PSO", "macro_f1"], P.loc[f"{protos[3][0]} | + GWO-PSO", "macro_f1"]
    a.annotate("", xy=(3.19, lo + 0.08), xytext=(0.3, hi + 0.06),
               arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.0, "connectionstyle": "arc3,rad=-0.15"})
    a.text(1.7, 1.05, f"inflation ≈ {hi - lo:.2f}", ha="center", fontsize=7.5, color=INK2)
    a.set_xticks(x, [p[1] for p in protos], fontsize=6.6)
    a.set_xlabel("CNN input and train/test split")
    a.set_ylabel("Macro-F1 (test, frozen MobileNetV2)")
    a.set_ylim(0, 1.22)
    a.set_yticks(np.arange(0, 1.01, 0.2))
    a.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.02), handlelength=1.0, columnspacing=0.8)
    grid(a)
    head(a, "a", "Photo copies across the split inflate scores", x=-0.18)
    rows = [("Flags from fine-tuned model,\nsaw the evaluation fold", *N.loc["fx_clean", ["dmF1_vs_ref", "ci95_low", "ci95_high"]], INK2, "o"),
            ("Flags from logistic regression,\nsaw the evaluation fold", *N.loc["fx_clean_lr", ["dmF1_vs_ref", "ci95_low", "ci95_high"]], INK2, "o"),
            ("Flags from logistic regression,\nleak-free (nested)", *N.loc["fx_clean_nested", ["dmF1_vs_ref", "ci95_low", "ci95_high"]], BLUE, "o")]
    forest(b, rows, "Δ macro-F1 from dropping flagged labels (CV)")
    b.set_xticks([-0.01, 0, 0.01, 0.02, 0.03])
    head(b, "b", "The label-cleaning gain was leakage", x=-1.05)
    save(fig, "fig1_leakage")


def fig2_test_performance():
    ys = positions()
    fig, axes = plt.subplots(1, 2, figsize=(W2, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, metric, xl, lim in ((axes[0], "macro_f1", "Macro-F1 (test)", (0.58, 0.84)),
                                (axes[1], "accuracy", "Accuracy (test)", (0.70, 0.89))):
        for y, (lab, T, name, c, m) in zip(ys, MODELS):
            r = row(T, name)
            if metric == "macro_f1" and pd.notna(r.get("macro_f1_std")):
                ax.plot([r[metric] - r.macro_f1_std, r[metric] + r.macro_f1_std], [y, y], color=c, lw=1.4)
            ax.plot(r[metric], y, m, color=c, ms=5.5, zorder=3)
            e = row(T, name, ens=True)
            if e is not None:
                ax.plot(e[metric], y, m, mec=c, mfc="white", mew=1.2, ms=5.5, zorder=4)
        ax.axvline(row(S22, MAIN22)[metric], color=BLUE, lw=0.7, alpha=0.5, zorder=1)
        ax.set_xlim(*lim)
        ax.set_xlabel(xl)
        dots_frame(ax)
        for _, a_, _ in GROUPS[1:]:
            ax.axhline(ys[a_] + 0.85, color=AXIS, lw=0.6)
    axes[0].set_yticks(ys, [m[0] for m in MODELS])
    for g, a_, b_ in GROUPS:
        axes[1].text(1.03, ys[a_:b_].mean(), g, transform=axes[1].get_yaxis_transform(), va="center", ha="left",
                     fontsize=7, color=INK2)
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="with handcrafted features"),
         plt.Line2D([], [], marker="s", ls="", color=ORANGE, label="without handcrafted features"),
         plt.Line2D([], [], marker="D", ls="", color=AQUA, label="photo-context model"),
         plt.Line2D([], [], marker="o", ls="", color=MUTED, label="baselines"),
         plt.Line2D([], [], marker="o", ls="", color=INK, label="mean over seeds (line = ± SD)"),
         plt.Line2D([], [], marker="o", ls="", color=INK, mfc="white", label="seed ensemble")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.45, -0.07), handletextpad=0.3,
               columnspacing=1.2)
    head(axes[0], "a", "Every model on the held-out test fold", x=-0.62)
    head(axes[1], "b")
    save(fig, "fig2_test_performance")


def fig3_significance():
    lab = {f"{n} + features": (BLUE, "o") for n, _ in BB} | {f"{n}, no features": (ORANGE, "s") for n, _ in BB}
    vs_main = [sig_row(k, SIG34[f"{k} vs {MAIN34}"], *lab[k]) for k in lab]
    vs_main += [sig_row("Improved MobileNetV2, no features", SIG22[f"{MAIN22} vs {NOHC22}"], ORANGE, "s", flip=True),
                sig_row("Context ensemble (post-hoc)", POST["Context ensemble vs Improved MobileNetV2 (main)"], AQUA, "D")]
    vs_t = [sig_row("Improved MobileNetV2", SIG22[f"{MAIN22} vs {TWEAKED}"], BLUE, "o")]
    vs_t += [sig_row(k, SIG34[f"{k} vs {TWEAKED}"], *lab[k]) for k in lab]
    vs_t += [sig_row("Crop-only ensemble (frozen)", SIG22[f"{CROP22} vs {TWEAKED}"], INK2, "D"),
             sig_row("Context ensemble", SIG22[f"{CTX22} vs {TWEAKED}"], AQUA, "D")]
    ext = "external main subset: Context ensemble vs "
    ctx = [sig_row("vs crop-only (same embeddings), test", POST["Context ensemble vs Crop-only ensemble"], AQUA, "D"),
           sig_row("vs crop-only (same embeddings), external", POST[ext + "Crop-only ensemble"], AQUA, "D"),
           sig_row("vs improved MobileNetV2, test", POST["Context ensemble vs Improved MobileNetV2 (main)"], AQUA, "D"),
           sig_row("vs improved MobileNetV2, external", POST[ext + "Improved MobileNetV2 (main)"], AQUA, "D")]
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(W2, 8.4), gridspec_kw={"hspace": 0.5, "height_ratios": [10, 11, 4]})
    fig.subplots_adjust(left=0.36, right=0.76, bottom=0.07)
    forest(a, vs_main, "Δ macro-F1 vs the improved MobileNetV2 (test)")
    forest(b, vs_t, "Δ macro-F1 vs tuned MobileNetV2 + GWO–PSO (test)")
    forest(c, ctx, "Δ macro-F1 of the context ensemble (post-hoc)")
    a.set_xlim(-0.05, 0.08)
    b.set_xlim(-0.03, 0.12)
    c.set_xlim(-0.08, 0.12)
    head(c, "c", "Photo context helps on our data, but not on the external set", x=-0.75, y=1.1)
    head(a, "a", "No stronger backbone beats the improved MobileNetV2", x=-0.75)
    head(b, "b", "The improved recipe beats the tuned GWO\u2013PSO baseline on 7 of 8 backbones", x=-0.75)
    fig.text(0.56, 0.012, "Line = 95% CI, bootstrap over photos. Filled marker: CI excludes 0; hollow: not significant.",
             ha="center", fontsize=7, color=INK2)
    save(fig, "fig3_significance")


def fig4_efficiency():
    C = pd.read_csv(RES / "cost.csv").set_index("config")
    pts = [("MobileNetV2", C.loc["c2_caug", "gflops"], row(S34, MAIN34), row(S22, NOHC22))]
    pts += [(n, C.loc[f"bb_{k}", "gflops"], row(S34, f"{n} + features"), row(S34, f"{n}, no features")) for n, k in BB]
    pts.sort(key=lambda p: p[1])
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 1.05})
    ys = np.arange(len(pts))[::-1]
    for y, (n, g, rw, rn) in zip(ys, pts):
        for r, c, m, dy in ((rw, BLUE, "o", 0.14), (rn, ORANGE, "s", -0.14)):
            a.plot([r.macro_f1 - r.macro_f1_std, r.macro_f1 + r.macro_f1_std], [y + dy] * 2, color=c, lw=1.4)
            a.plot(r.macro_f1, y + dy, m, color=c, ms=5.5, zorder=3)
    a.set_yticks(ys, [f"{n}\n{g:.1f} GFLOPs" for n, g, _, _ in pts])
    a.set_xlim(0.69, 0.82)
    a.set_ylim(-0.6, len(pts) - 0.4)
    a.set_xlabel("Macro-F1 (test, mean ± SD)")
    a.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=BLUE, label="with features"),
                      plt.Line2D([], [], marker="s", ls="", color=ORANGE, label="without")],
             loc="upper center", ncol=2, handletextpad=0.3, bbox_to_anchor=(0.4, -0.2))
    dots_frame(a)
    head(a, "a", "Same accuracy at 1/15 of the compute", x=-0.55)
    feat = C.loc["facebook/sam-vit-base", "cpu_b1_ms"] + C.loc["handcrafted()", "cpu_b1_ms"] + C.loc["s10_inputs", "cpu_b1_ms"]
    bars = [("MobileNetV2", C.loc["fx_nohc", "cpu_b1_ms"], 0), ("MobileNetV2 + features", C.loc["c2_caug", "cpu_b1_ms"], feat)]
    bars += sorted([(n, C.loc[f"bb_{k}", "cpu_b1_ms"], 0) for n, k in BB], key=lambda t: t[1])
    yb = np.arange(len(bars))[::-1]
    for y, (n, net, f) in zip(yb, bars):
        b.barh(y, net, 0.6, color=INK2)
        if f:
            b.barh(y, f, 0.6, left=net + 8, color=BLUE)
        b.text(net + f + 25, y, f"{net + f:,.0f} ms", va="center", fontsize=7)
    b.set_yticks(yb, [t[0] for t in bars])
    b.set_xlim(0, 1250)
    b.set_xlabel("CPU time per lesion, batch 1 (ms)")
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=INK2, label="network"),
                      plt.Rectangle((0, 0), 1, 1, color=BLUE, label="SAM mask +\nhandcrafted features")],
             loc="center right", handlelength=1.0, bbox_to_anchor=(1.0, 0.4))
    b.tick_params(axis="y", length=0)
    grid(b, "x")
    head(b, "b", "Handcrafted features dominate CPU time", x=-0.62)
    save(fig, "fig4_efficiency")


def feature_pairs():
    """Test-fold with - without handcrafted features per backbone (3 seeds), photo bootstrap; cached."""
    f = RES / "fig_feature_pairs.json"
    if f.exists():
        return json.load(open(f))
    D, y, groups, te = test_split()
    out = {}
    for n, k in BB:
        pw = member_probs(f"ft:bb_{k}", SEEDS[:3], te).argmax(2)
        pn = member_probs(f"ft:bb_{k}_nohc", SEEDS[:3], te).argmax(2)
        out[n] = cluster_bootstrap(y, pn, pw, groups)  # delta = with - without
    json.dump(out, open(f, "w"), indent=2)
    return out


def fig5_handcrafted():
    L = pd.read_csv(RES / "learning_curve.csv")
    fig = plt.figure(figsize=(W2, 5.6))
    top = fig.add_gridspec(1, 2, left=0.09, right=0.97, top=0.93, bottom=0.6, wspace=0.12)
    bot = fig.add_gridspec(1, 1, left=0.33, right=0.74, top=0.43, bottom=0.08)
    a, b, c = fig.add_subplot(top[0]), fig.add_subplot(top[1]), fig.add_subplot(bot[0])
    b.sharey(a)
    for ax, (mw, mn) in ((a, ("frozen Full (CNN + GWO-PSO)", "frozen CNN-only (A1)")),
                         (b, ("fine-tuned MobileNetV2 (hc)", "fine-tuned MobileNetV2 (nohc)"))):
        for name, col, m, lab in ((mw, BLUE, "o", "with handcrafted features"), (mn, ORANGE, "s", "without")):
            d = L[L.model == name].sort_values("train_frac")
            ax.plot(d.train_frac * 100, d.mF1, marker=m, color=col, label=lab, ms=5)
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
        ax.minorticks_off()
        ax.set_xlabel("Training photos used (%)")
        grid(ax)
    a.set_ylabel("Macro-F1 (CV, out-of-fold)")
    a.legend(loc="upper left", handletextpad=0.3)
    plt.setp(b.get_yticklabels(), visible=False)
    head(a, "a", "Frozen CNN: features help at every data size", x=-0.16)
    head(b, "b", "Fine-tuned CNN: no consistent gain", x=0.0)
    fp = feature_pairs()
    rows = [sig_row("Frozen MobileNetV2", SIG22[f"{FROZEN} vs {A1}"], BLUE, "o"),
            sig_row("Fine-tuned improved MobileNetV2", SIG22[f"{MAIN22} vs {NOHC22}"], BLUE, "o")]
    rows += [sig_row(f"Fine-tuned {n}", fp[n], BLUE, "o") for n, _ in BB]
    forest(c, rows, "Δ macro-F1, with − without handcrafted features (test)")
    c.set_xlim(-0.07, 0.07)
    head(c, "c", "Test fold: the features help only the frozen model", x=-0.72)
    save(fig, "fig5_handcrafted_features")


def heat(ax, X, xt, yt, vfmt):
    ax.imshow(X, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            ax.text(j, i, vfmt(X[i, j]), ha="center", va="center", fontsize=6.3,
                    color="white" if X[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(xt)), xt, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(yt)), yt)
    ax.tick_params(length=0)
    ax.set_frame_on(False)
    ax.set_xticks(np.arange(0.5, X.shape[1] - 1), minor=True)  # inner cell borders only
    ax.set_yticks(np.arange(0.5, X.shape[0] - 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)


def fig6_per_class():
    cls = [f"f1_{c}" for c in CLASSES]
    M = np.array([[row(T, name)[k] for k in cls] for _, T, name, _, _ in MODELS])
    fig = plt.figure(figsize=(W2, 4.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.95)
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    names = [CLASS_NAME[c] for c in CLASSES]
    heat(a, M, names, [m[0] for m in MODELS], lambda v: f"{v:.2f}")
    head(a, "a", "F1 per class (test, mean over seeds)", x=-1.05, y=1.02)
    D, y, _, te = test_split()
    pred = member_probs("ft:v2_mnv2_dual", SEEDS, te).mean(0).argmax(1)
    cm = np.array([[np.sum((y == i) & (pred == j)) for j in range(len(CLASSES))] for i in range(len(CLASSES))], float)
    heat(b, cm / cm.sum(1, keepdims=True), names, [f"{n} (n={int(cm[i].sum())})" for i, n in enumerate(names)],
         lambda v: f"{v * 100:.0f}")
    b.set_xlabel("Predicted class")
    b.set_ylabel("True class")
    head(b, "b", "Proposed model: errors stay in the acne family (% of true class)", x=-0.72, y=1.02)
    save(fig, "fig6_per_class")


def fig7_external():
    from s23_external import label_agreement
    A = label_agreement().sort_values("agreement")
    Mx = pd.read_csv(EXT / "external_v2_models.csv")
    Ex = pd.read_csv(EXT / "external_v2_extra.csv")
    Mx, Ex = Mx[Mx.subset == "main"].set_index("model"), Ex[Ex.subset == "main"].set_index("model")
    ext_models = [("Frozen MobileNetV2 (CNN only)", A1, MUTED, "s"), ("Frozen MobileNetV2 + GWO–PSO", FROZEN, MUTED, "o"),
                  ("Improved MobileNetV2", MAIN22, BLUE, "o"), ("Improved MobileNetV2, no features", NOHC22, ORANGE, "s"),
                  ("Crop-only ensemble (frozen)", CROP22, INK2, "D"), ("Context ensemble", CTX22, AQUA, "D")]
    fig = plt.figure(figsize=(W2, 4.6))
    ga = fig.add_gridspec(1, 1, left=0.3, right=0.8, top=0.93, bottom=0.62)
    gb = fig.add_gridspec(1, 3, left=0.3, right=0.98, top=0.42, bottom=0.08, wspace=0.12)
    a = fig.add_subplot(ga[0])
    ys = np.arange(len(A))
    for y, (cname, r) in zip(ys, A.iterrows()):
        a.barh(y, r.agreement, 0.62, color=BLUE if r.agreement >= 0.8 else LIGHT)
        a.text(r.agreement + 0.015, y, f"{r.agreement:.2f}  (n = {int(r.n_pairs)})", va="center", fontsize=7)
    a.axvline(0.8, color=INK, lw=0.8)
    a.text(0.815, -0.95, "≥ 0.8: agreed classes", ha="left", va="center", fontsize=7)
    a.set_yticks(ys, [CLASS_NAME[c] for c in A.index])
    a.set_ylim(-1.3, len(A) - 0.4)
    a.set_xlim(0, 1.25)
    a.set_xticks(np.arange(0, 1.01, 0.2))
    a.set_xlabel("Share of shared lesions given the same class by both datasets")
    a.tick_params(axis="y", length=0)
    grid(a, "x")
    head(a, "a", "The two datasets label acne-type lesions differently", x=-0.25)
    panels = [("Fine (6 classes)", Mx, "mF1", "ci95_low", "ci95_high", (0.38, 0.62)),
              ("Coarse (3 groups)", Ex, "coarse_mF1", "coarse_ci95_low", "coarse_ci95_high", (0.88, 1.0)),
              ("Agreed classes only", Ex, "agree_mF1", "agree_ci95_low", "agree_ci95_high", (0.55, 0.95))]
    yy = np.arange(len(ext_models))[::-1]
    for k, (t, T, v, lo, hi, lim) in enumerate(panels):
        ax = fig.add_subplot(gb[k])
        for y, (lab, name, c, m) in zip(yy, ext_models):
            r = T.loc[name]
            ax.plot([r[lo], r[hi]], [y, y], color=c, lw=1.4)
            ax.plot(r[v], y, m, color=c, ms=5.5, zorder=3)
        ax.set_xlim(*lim)
        ax.set_title(t, loc="left", fontsize=8)
        ax.set_xlabel("Macro-F1 (external)")
        ax.set_ylim(-0.6, len(ext_models) - 0.4)
        dots_frame(ax)
        if k == 0:
            ax.set_yticks(yy, [m[0] for m in ext_models])
            head(ax, "b", "Independent Facial Skin dataset, 390 lesions (line = 95% CI)", x=-1.15, y=1.17)
        else:
            ax.set_yticks(yy, [""] * len(yy))
    save(fig, "fig7_external")


def fig8_subgroups():
    G = pd.read_csv(RES / "test_backbones_subgroups.csv")       # 8 backbones, 3 seeds -> shaded range
    G5 = pd.read_csv(RES / "final_v2_subgroups.csv")            # named models, 5 seeds (s22)
    bb = [f"{n} + features" for n, _ in BB] + [f"{n}, no features" for n, _ in BB]
    ita = ["brown/dark(<10)", "tan(10-28)", "intermediate(28-41)", "light(41-55)", "very light(>55)"]
    ita_lab = ["Brown/dark\n(<10)", "Tan\n(10–28)", "Intermediate\n(28–41)", "Light\n(41–55)", "Very light\n(>55)"]
    size = ["small(<64px)", "large(>=64px)"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw={"width_ratios": [2.4, 1], "wspace": 0.25},
                               sharey=True)
    for ax, key, groups, labels in ((a, "skin_tone_ITA", ita, ita_lab),
                                    (b, "lesion_size", size, ["Small\n(<64 px)", "Large\n(≥64 px)"])):
        g = G[G.breakdown == key].set_index(["group", "model"])
        g5 = G5[G5.breakdown == key].set_index(["group", "model"])
        x = np.arange(len(groups))
        lo = [g.loc[[(s, m) for m in bb], "accuracy"].min() for s in groups]
        hi = [g.loc[[(s, m) for m in bb], "accuracy"].max() for s in groups]
        ax.fill_between(x, lo, hi, color=LIGHT, alpha=0.8, lw=0, label="range of the 8 stronger backbones")
        for name, col, m, lab in ((TWEAKED, MUTED, "o", "tuned MobileNetV2 + GWO–PSO"),
                                  (MAIN22, BLUE, "o", "improved MobileNetV2"),
                                  (CTX22, AQUA, "D", "context ensemble")):
            ax.plot(x, [g5.loc[(s, name), "accuracy"] for s in groups], marker=m, color=col, label=lab)
        n = [int(g5.loc[(s, MAIN22), "n"]) for s in groups]
        ax.set_xticks(x, [f"{l}\nn = {k}" for l, k in zip(labels, n)], fontsize=6.8)
        ax.set_xlim(-0.3, len(groups) - 0.7)
        grid(ax)
    a.set_ylabel("Accuracy (test)")
    a.set_ylim(0.6, 1.0)
    a.set_xlabel("Skin tone (ITA, degrees): darker → lighter")
    b.set_xlabel("Lesion size")
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12), handletextpad=0.4, columnspacing=1.5)
    head(a, "a", "Very light skin is the weakest group for every model", x=-0.08)
    head(b, "b", "Large lesions are easier", x=-0.05)
    save(fig, "fig8_subgroups")


if __name__ == "__main__":
    setup()
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig1_leakage, fig2_test_performance, fig3_significance, fig4_efficiency, fig5_handcrafted,
              fig6_per_class, fig7_external, fig8_subgroups):
        f()
