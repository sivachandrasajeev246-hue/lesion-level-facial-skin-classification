# Facial lesion analysis app (Streamlit demo)

**Start:** double-click `run_app.bat`, then open http://localhost:8501. Upload a face photo, or pick an example photo (fold-4 CV photos).

## What it does
1. **Resize:** the photo is resized to 640x640, like the training data.
2. **Detect:** a YOLOv8-s lesion detector finds the lesions (`code/rerun/s49_detector.py`).
   - Trained on split-v2 CV folds 1-3, early-stopped on fold 4. The test fold 0 was never used.
   - Fold-4 detector score: precision 0.39, recall 0.34, mAP50 0.25, mAP50-95 0.07.
   - Small lesions are hard to detect, so the app's default confidence is 0.10 (lower = more lesions).
3. **Classify:** the Plan A context ensemble (3 set-transformer members x 5 seeds) labels each lesion, using all lesions in the photo.
   - `check_reproduction.py` confirms the app pipeline reproduces the stored Plan A predictions exactly when given the original boxes: features identical, embedding cosine 1.0000, probability difference 0.0000.
4. **Show:** circles or boxes coloured by label, counts per label, and a results table you can download as CSV.

## Explainability tab (per lesion)
1. **Class probabilities**, with a warning when the top probability is below 0.5.
2. **Grad-CAM** on the lesion crop and on the surrounding-skin crop (ConvNeXt-T member, 5 seeds averaged).
3. **Context influence:** a leave-one-out test of which other lesions in the photo changed this lesion's label.
4. **Input contributions:** occlusion. Each input block (image crops, colour/texture, size, shape, colour contrast, photo context) is replaced by its training mean, and the drop in p(label) is shown.

## Limits
- The classifier was trained on hand-drawn boxes, and detector boxes differ from them. App accuracy on new photos is therefore unknown and likely below the paper numbers (0.856 / 0.789).
- Blackhead and darkspot are the weakest labels.
- Research demo only, not for diagnosis.

## Files
- `lesion_pipeline.py`: the pipeline and the explanations
- `streamlit_app.py`: the user interface
- `cache/scalers.npz`: training scalers, rebuilt automatically if deleted
- Detector weights: `code/rerun/outputs/detector/run/weights/best.pt`
