# Lesion-Level Classification of Facial Skin Conditions Using Multimodal Deep Learning

Code for the paper *Lesion-Level Classification of Facial Skin Conditions Potentially Associated with Micronutrient
Imbalance Using Multimodal Deep Learning* (Scientific Reports, under revision).

The repository contains the full, leakage-free evaluation pipeline:

- the photograph-grouped, duplicate-free split;
- handcrafted features with GWO–PSO selection on training data only;
- fine-tuned and frozen baselines, including EfficientNet-B0, ConvNeXt-T, Swin-T and DINOv2-S;
- the photo-context set transformer;
- one-time test evaluation, five-fold rotation, external validation, explainability, the end-to-end detector test and
  a demo app.

> **Research code only.** The model recognizes visible skin conditions that are *potentially* associated with
> micronutrient imbalance. It does not diagnose nutritional status and is not a medical device.

## Main results

Results on the held-out test fold of split v2 (111 photographs, 2,814 lesions; one evaluation, fixed before the run):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Original model (frozen MobileNetV2 + GWO–PSO), grouped split | 0.745 | 0.658 |
| Improved MobileNetV2 | 0.816 | 0.759 |
| **Photo-context ensemble** (mean of 5 seeds) | **0.856** | **0.789** |
| Photo-context ensemble, 5-seed ensemble | 0.865 | 0.809 |
| Photo-context ensemble, members re-selected on duplicate-free CV | 0.843 | 0.753 |
| Photo-context ensemble, 5-fold rotation over all 597 photographs | 0.817 | 0.761 |

The tables behind every number are in `code/rerun/outputs/results/` and `external/results/`.

## Repository layout

```
app/                         Streamlit demo: detector + context classifier + explanations
code/rerun/                  the pipeline, one script per step (s01 ... s59)
  common.py                  paths, classes, seeds, split helper
  trainutil.py, ckpt.py      training utilities and checkpoint format
  outputs/split_v2.csv       photograph-grouped, duplicate-free folds (fold_v2 = 0 is the test fold)
  outputs/results/           result tables (.csv) and test protocols fixed before each run (prereg_*.json)
  Checkpoints/README.md      checkpoint format (weights are not included)
external/
  cohort/                    external cohort: duplicate check and kept photographs, label mapping
  results/                   external-validation results
```

## Data (not included)

The images cannot be redistributed. Download them from the original sources and place them as shown:

| Dataset | Use | Place at |
|---|---|---|
| Micronutrient Deficiency Data, IEEE Dataport, https://doi.org/10.21227/e5pe-qe60 (Roboflow export, 2,677 images = 3 augmented copies of 597 photographs) | training and test | `MicronutrientDeficiencyData-1/MicronutrientDeficiencyData-1/{train,valid,test}/` |
| Facial Skin v2 (Roboflow Universe, MIT), https://universe.roboflow.com/ycphacks24bullets/facial-skin-x1pye | external test only | `Facial Skin.v2i.yolov5pytorch/` |

`code/rerun/outputs/split_v2.csv` assigns every source photograph (`group`, the file name without Roboflow's
`.rf.<hash>` suffix) to a fold, so the exact split can be rebuilt from the downloaded export.

## Installation

Tested with Python 3.10, PyTorch 2.5.1 (CUDA 12.1) on Windows 11 with an NVIDIA GPU.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The pretrained backbones (timm) and SAM (`facebook/sam-vit-base`, Hugging Face) are downloaded automatically on the first
run.

## Reproducing the paper

Run the scripts from `code/rerun/`. Each script's docstring describes its inputs, outputs and command-line options.
The `.bat` files run the long steps in a visible window and log to `outputs/`.

| Step | Scripts | Paper |
|---|---|---|
| 1. ROI extraction, handcrafted features, skin tone (ITA) | `s01_extract.py` | Methods: data, features |
| 2. Duplicate audit and duplicate-free split v2 | `s18_internal_dupes.py`, `s19_split_v2.py` | Methods: evaluation |
| 3. Frozen embeddings and SAM lesion masks | `s02_embed.py`, `s09_masks.py`, `s10_inputs.py` | Methods: models |
| 4. GWO–PSO feature selection (training folds only) | `s03_fs.py` | Methods: feature selection |
| 5. Original model under four evaluation protocols, ablation | `s04_models.py` | Results: evaluation protocol (Table 2); Suppl. Table S4 |
| 5b. Tuned original model (T1–T5) | `s06_tweaks.py` | Results: test (Table 3) |
| 6. Improved MobileNetV2 and CV screens | `s12_train.py` (`s12_configs.py`), `s21`, `s27`, `s29`, `s30` | Results; Suppl. Table S3 |
| 7. Photo-context set transformer, ensemble selection on CV | `s13_context.py`, `s15_ensemble.py`, `s40`–`s47` | Methods: context model |
| 8. One-time test on split v2 | `s22_final_v2.py`, `s34_test_backbones.py`, `s37_posthoc_context.py` | Results: test |
| 9. Five-fold rotation with nested selection | `s48_rotation.py` (`run_rotation.bat`) | Results: rotation |
| 10. Features with/without, learning curves, cost | `s32_learning_curve.py`, `s33_cost.py`, `s07_deploy.py` | Results: features, cost |
| 11. External validation and label agreement | `s17_external_dedup.py`, `s23_external.py`, `s24_label_agreement.py`, `s35` | Results: external |
| 12. Detector, end-to-end test, explainability | `s49_detector.py`, `s50_explain.py` | Results: explainability, end-to-end |
| 13. Figures | `s38`, `s51`, `s53`, `s56`–`s59` (written to `Doc/paper/figures/`) | Figures |

Every test evaluation was fixed before it was run. The protocol of each run (models, seeds, metrics, comparisons) is
stored in `outputs/results/prereg_*.json` and `*_preregistration.json`, and each test fold was scored once.
The test fold (`fold_v2 = 0`) is never used for training, feature selection, balancing or model selection.

## Demo app

`app/` contains a Streamlit demo with these steps:

1. detect the lesions;
2. classify them with the context ensemble;
3. show Grad-CAM, occlusion and context influence.

It needs the trained weights, which are not included, so first run steps 1–12, then:

```bash
streamlit run app/streamlit_app.py
```

See `app/README.md` for details and limits.

## Citation

If you use this code, please cite the paper (citation will be added after publication).

## License

Code: MIT License (see `LICENSE`). The datasets keep their own licenses.
