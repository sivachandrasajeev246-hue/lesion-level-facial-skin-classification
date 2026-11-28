"""Named configs for s12_train.py (every key not given falls back to s12_train.DEFAULT)."""

# Paper model + tweaks T1-T5 (s06), re-expressed for the new trainer: the reference point for Phase 2.
BASE = dict(backbone="mobilenetv2", rgb="tight13", hc="gwo", fusion="proj", loss="wce", freeze_frac=0.24,
            aug="flip", tta=True)
# Phase 2A recipe candidate: logit-adjusted loss + LP-FT + EMA + warm-up/cosine + longer schedule
RECIPE = dict(BASE, loss="la", lpft=True, ema=0.999, warmup=1, epochs=25, patience=6)
# Phase 1 winners: dual crop, geometry/shape/contrast features, group weighting; 2A winner: logit adjustment
CORE = dict(rgb2="ctx25", hc="gwo+geom+shape+contrast", hc_file="features_v2.csv", group_weight=True, loss="la")

CONFIGS = {
    "smoke": dict(BASE, epochs=3, limit=600, patience=5),
    "smoke_resume": dict(BASE, epochs=8, limit=3000, patience=10, ema=0.99),
    "smoke_dual": dict(BASE, epochs=2, limit=400, rgb2="ctx25", hc="gwo+geom+shape+contrast",
                       hc_file="features_v2.csv", group_weight=True, lpft=True, fusion="gated"),
    "smoke_mask": dict(BASE, epochs=2, limit=400, extra=["mask_t13", "clues_t13"]),
    "base_t15": BASE,
    "base_t15_cnn": dict(BASE, hc="none"),
    # --- Phase 2A: loss / training recipe (inputs fixed to the paper model) ---
    "p2a_ce": dict(BASE, loss="ce"),
    "p2a_la": dict(BASE, loss="la"),
    "p2a_ldam": dict(BASE, loss="ldam_drw"),
    "p2a_la_gw": dict(BASE, loss="la", group_weight=True),
    "p2a_recipe": RECIPE,
    "p2a_recipe_affine": dict(RECIPE, aug="affine"),
    # --- Phase 2B: Phase-1 inputs (dual crop, core tabular features, group weights) on the best 2A loss ---
    "p2b_mnv2_dual": dict(BASE, **CORE),
    "p2b_mnv2_maskclue": dict(BASE, **{**CORE, "rgb2": None}, extra=["mask_t13", "clues_t13"]),
    "p2b_dinos_dual": dict(BASE, **CORE, backbone="dinov2_s", freeze_frac=0.5, lr=5e-5, head_lr=1e-3),
}

# --- Colour-variation screen (s21), on the duplicate-safe split v2; reference = p2b_mnv2_dual ---
_C0 = dict(CONFIGS["p2b_mnv2_dual"], split="v2")
CONFIGS.update({
    "c0_v2_base": _C0,
    "c1_skn": dict(_C0, rgb="tight13_skn", rgb2="ctx25_skn"),
    "c2_caug": dict(_C0, caug=True),
    "c3_skn_caug": dict(_C0, rgb="tight13_skn", rgb2="ctx25_skn", caug=True),
    "smoke_colour": dict(_C0, rgb="tight13_skn", rgb2="ctx25_skn", caug=True, epochs=1, limit=300),
})

# --- s22 final on split v2: main model (+ colour aug, chosen in s21) and its no-handcrafted-features ablation ---
CONFIGS.update({
    "v2_mnv2_dual": dict(_C0, caug=True),
    "v2_mnv2_dual_nohc": dict(_C0, caug=True, hc="none"),
})

# --- multi-source screen (s25 sources, one head each), CV on split v2; reference = c2_caug (same recipe) ---
CONFIGS.update({
    "ms1_fs": dict(_C0, caug=True, sources=["facial_skin"]),
    "ms2_fs_bm_tn": dict(_C0, caug=True, sources=["facial_skin", "barely_mirror", "tan_nhang"]),
    "ms3_all": dict(_C0, caug=True, sources=["facial_skin", "barely_mirror", "tan_nhang", "eastwest_acne"]),
    "smoke_ms": dict(_C0, caug=True, sources=["facial_skin", "barely_mirror", "tan_nhang"], epochs=1, limit=300),
})

# --- s28 fix screen (plan 2026-10-29): c2_caug + exactly one change each; CV folds 1-4 of split v2, seed 42 ---
_F = dict(_C0, caug=True)
PHONE = "^photo_2024-05-14"
COARSE = [0, 1, 2, 2, 0, 3]  # acne, nodules -> inflammatory | blackhead -> comedonal | darkspot, freckle -> pigment | redness
CONFIGS.update({
    "fx_nophone": dict(_F, drop_groups=PHONE),                                        # B1a phone session out of training
    "fx_phone_w03": dict(_F, group_scale={PHONE: 0.3}),                               # B1b phone session down-weighted
    "fx_clean": dict(_F, drop_rows="diagnose/problems/cleanlab_flags_v2.csv"),        # B2 cleanlab flags out of training
    "fx_minwin": dict(_F, rgb="tight13_min48", rgb2="ctx25_min128"),                  # B3 minimum crop window
    "fx_hier": dict(_F, coarse_head=COARSE),                                          # B4 auxiliary coarse-group head
    "fx_gated": dict(_F, fusion="gated", hc_dropout=0.3),                             # B5 gated fusion + feature dropout
    "fx_nohc": dict(_F, hc="none"),                                                   # B5b no handcrafted features
    "fx_tau15": dict(_F, tau=1.5),                                                    # B6 stronger logit adjustment
    "fx_effb0": dict(_F, backbone="efficientnet_b0"),                                 # B7 EfficientNet-B0 backbone
    "ms3_all_w03": dict(CONFIGS["ms3_all"], source_weight=0.3),                       # B8 extra sources down-weighted
    "fx_clean_nested": dict(_F, drop_rows="diagnose/problems/cleanlab_flags_nested.csv"),  # leak-free fx_clean (s30)
    "smoke_fx": dict(_F, coarse_head=COARSE, drop_groups=PHONE, group_scale={"^levle3_72": 0.5}, epochs=1, limit=300),
    "fx_clean_lr": dict(_F, drop_rows="diagnose/problems/cleanlab_flags_lr.csv"),  # control: s30 classifier, not nested
    "smoke_nested":dict(_F, drop_rows="diagnose/problems/cleanlab_flags_nested.csv", epochs=1, limit=300),
    "smoke_effb0": dict(_F, backbone="efficientnet_b0", epochs=1, limit=300),
})

# --- stronger backbones on _F (CV split v2): each as is, without handcrafted features, and with nested cleanlab drops ---
NESTED = "diagnose/problems/cleanlab_flags_nested.csv"
_BB = {"convnext": dict(backbone="convnext_tiny", freeze_frac=0.3, lr=5e-5, head_lr=1e-3),  # 0.3: late stage 3 + 4 train
       # grad_ckpt: same maths, less memory - ConvNeXt-T spilled into shared GPU memory on the 4 GB card (4-5x slower)
       "swin": dict(backbone="swin_t", freeze_frac=0.3, lr=5e-5, head_lr=1e-3, grad_ckpt=True),
       "dinov2": dict(backbone="dinov2_s", freeze_frac=0.5, lr=5e-5, head_lr=1e-3, grad_ckpt=True),  # p2b_dinos_dual
       "effb0": dict(backbone="efficientnet_b0")}                                    # = fx_effb0
for _k, _v in _BB.items():
    CONFIGS.update({f"bb_{_k}": dict(_F, **_v), f"bb_{_k}_nohc": dict(_F, **_v, hc="none"),
                    f"bb_{_k}_clean": dict(_F, **_v, drop_rows=NESTED)})
CONFIGS.update({"smoke_convnext": dict(_F, **_BB["convnext"], epochs=1, limit=300),
                "smoke_swin": dict(_F, **_BB["swin"], epochs=1, limit=300)})

# --- learning curve: seeded fraction of the training photos (100% = c2_caug / fx_nohc) ---
for _p in (10, 25, 50):
    CONFIGS.update({f"lc_{_p}_hc": dict(_F, train_frac=_p / 100), f"lc_{_p}_nohc": dict(_F, hc="none", train_frac=_p / 100)})

PHASE = {"smoke": "smoke", "smoke_resume": "smoke", "smoke_dual": "smoke", "smoke_mask": "smoke", "smoke_colour": "smoke",
         "smoke_ms": "smoke", "smoke_fx": "smoke", "smoke_nested": "smoke","smoke_effb0": "smoke",
         "smoke_convnext": "smoke", "smoke_swin": "smoke"}
