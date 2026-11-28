"""Facial lesion analysis demo: automatic lesion detection, Plan A context-ensemble labels, and explanations.

Run:  streamlit run app/streamlit_app.py
Research demo only - not a medical device.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from lesion_pipeline import CLASSES, COLORS, Pipeline, draw

st.set_page_config(page_title="Facial lesion analysis", layout="wide")


@st.cache_resource(show_spinner="Loading models (first time ~1 min)...")
def load():
    return Pipeline()


def hexcol(lab):
    r, g, b = COLORS[lab]
    return f"#{r:02x}{g:02x}{b:02x}"


def label_bars(series, value):
    """Bar chart with each label in its legend colour and bold axis labels."""
    import altair as alt
    d = pd.DataFrame({"label": series.index, value: series.values})
    return (alt.Chart(d).mark_bar().encode(
        y=alt.Y("label:N", sort=CLASSES, title=None,
                axis=alt.Axis(labelFontSize=15, labelFontWeight="bold", labelOverlap=False, labelLimit=200)),
        x=alt.X(f"{value}:Q", title=value),
        color=alt.Color("label:N", scale=alt.Scale(domain=CLASSES, range=[hexcol(c) for c in CLASSES]),
                        legend=None),
        tooltip=["label", value]).properties(height=300))


def overlay(crop, cam):
    cam = np.clip(cam, 0, 1)  # cubic upsampling overshoots below 0; unclipped values wrap to bright red in uint8
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (0.55 * crop + 0.45 * heat).astype(np.uint8)


st.title("Facial skin lesion analysis")
st.caption("Detector (YOLOv8, trained on CV folds) + Plan A context ensemble (3 set-transformer members x 5 seeds). "
           "Research demo, not a diagnosis.")

with st.sidebar:
    st.header("Settings")
    up = st.file_uploader("Face photo", type=["jpg", "jpeg", "png", "bmp"])
    conf = st.slider("Detection confidence", 0.05, 0.9, 0.10, 0.05,
                     help="Lower = more lesions found (more false alarms).")
    shape = st.radio("Mark lesions with", ["box", "circle"], horizontal=True)
    names = st.checkbox("Show label name on each box", value=True)
    min_prob = st.slider("Hide labels below probability", 0.0, 0.9, 0.0, 0.05)
    show = st.multiselect("Labels to show", CLASSES, default=CLASSES)
    st.markdown("<div style='font-size:22px;font-weight:800;margin-top:8px'>Legend</div>", unsafe_allow_html=True)
    for c in CLASSES:
        st.markdown(f"<div style='display:flex;align-items:center;gap:10px;margin:6px 0'>"
                    f"<span style='display:inline-block;width:26px;height:20px;border:4px solid {hexcol(c)};"
                    f"border-radius:3px'></span>"
                    f"<span style='font-size:21px;font-weight:800;color:{hexcol(c)}'>{c}</span></div>",
                    unsafe_allow_html=True)

    EXAMPLES = sorted((Path(__file__).parent / "examples").glob("*.jpg"))
    example = st.selectbox("...or try an example photo", ["(none)"] + [p.name for p in EXAMPLES])

if up is None and example == "(none)":
    st.info("Upload a face photo (or pick an example) in the sidebar. Photos are resized to 640x640 like the "
            "training data.")
    st.stop()

pipe = load()
if up is not None:
    data, name = up.getvalue(), up.name
else:
    data, name = (Path(__file__).parent / "examples" / example).read_bytes(), example
img = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
key = (name, len(data), conf)
if st.session_state.get("key") != key:
    with st.spinner("Detecting lesions, segmenting (SAM), computing features and classifying..."):
        st.session_state.res = pipe.run(img, conf=conf)
        st.session_state.key = key
        st.session_state.pop("explain", None)
res = st.session_state.res
boxes, P = res["boxes"], res["P"]
if not boxes:
    st.warning("No lesions detected. Try a lower detection confidence.")
    st.stop()

labels = [CLASSES[int(p.argmax())] for p in P]
tab1, tab2, tab3 = st.tabs(["Lesions", "Explainability", "About the model"])

with tab1:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.image(draw(res["img"], boxes, P, shape=shape, min_prob=min_prob, show=show, names=names),
                 caption=f"{len(boxes)} lesions detected (numbers = lesion id)", use_container_width=True)
    with c2:
        counts = pd.Series(labels).value_counts().reindex(CLASSES, fill_value=0)
        st.subheader("Counts per label")
        st.altair_chart(label_bars(counts, "lesions"), use_container_width=True)
        df = pd.DataFrame({"id": range(len(boxes)), "label": labels,
                           "probability": P.max(1).round(3),
                           "2nd label": [CLASSES[int(np.argsort(p)[-2])] for p in P],
                           "detector conf": [round(b[4], 2) for b in boxes],
                           "size px": [max(b[2] - b[0], b[3] - b[1]) for b in boxes]})
        df["flag"] = np.where(df.probability < 0.5, "uncertain", "")
        st.dataframe(df, hide_index=True, use_container_width=True, height=380)
        st.download_button("Download results (CSV)", df.to_csv(index=False), "lesions.csv", "text/csv")

with tab2:
    i = st.selectbox("Lesion to explain", range(len(boxes)),
                     format_func=lambda n: f"#{n}  {labels[n]}  (p={P[n].max():.2f})")
    k = int(P[i].argmax())
    ca, cb = st.columns([2, 3])
    with ca:
        st.image(draw(res["img"], boxes, P, shape=shape, highlight=i, show=None),
                 caption=f"Lesion #{i} highlighted", use_container_width=True)
    with cb:
        st.subheader("1. Class probabilities")
        st.altair_chart(label_bars(pd.Series(P[i], index=CLASSES), "probability"), use_container_width=True)
        if P[i].max() < 0.5:
            st.warning("Low confidence: the model is unsure about this lesion.")
    if st.button("Compute explanations for this lesion", type="primary"):
        with st.spinner("Grad-CAM, context influence and feature occlusion..."):
            st.session_state.explain = (i, pipe.gradcam(res, i), pipe.context_influence(res, i),
                                        pipe.feature_contributions(res, i))
    ex = st.session_state.get("explain")
    if ex and ex[0] == i:
        _, cams, infl, contrib = ex
        st.subheader("2. Grad-CAM: which pixels drove the label")
        g1, g2, g3, g4 = st.columns(4)
        g1.image(res["crops"]["tight13"][i], caption="lesion crop", use_container_width=True)
        g2.image(overlay(res["crops"]["tight13"][i], cams["tight13"]), caption="Grad-CAM (lesion)",
                 use_container_width=True)
        g3.image(res["crops"]["ctx25"][i], caption="surrounding skin", use_container_width=True)
        g4.image(overlay(res["crops"]["ctx25"][i], cams["ctx25"]), caption="Grad-CAM (surroundings)",
                 use_container_width=True)
        st.caption("From the ConvNeXt-T member (5 seeds averaged); red = most important for the predicted label.")

        st.subheader("3. Context influence: which other lesions changed this label")
        if infl:
            top = infl[:8]
            st.dataframe(pd.DataFrame({"other lesion": [f"#{j} {labels[j]}" for j, _ in top],
                                       f"effect on p({CLASSES[k]})": [round(v, 4) for _, v in top]}),
                         hide_index=True, use_container_width=True)
            st.caption("Leave-one-out: positive = that lesion's presence raised the probability of this label.")
            st.image(draw(res["img"], [boxes[i]] + [boxes[j] for j, _ in top[:3]],
                          np.vstack([P[i]] + [P[j] for j, _ in top[:3]]), shape=shape, highlight=0),
                     caption="This lesion (thick) and its 3 most influential neighbours", width=420)
        else:
            st.info("Only one lesion in the photo: no context.")

        st.subheader("4. Input contributions (occlusion)")
        st.bar_chart(pd.Series(contrib))
        st.caption("Drop in p(predicted label) when that input block is replaced by its training average. "
                   "Larger = the model relied on it more.")

with tab3:
    st.markdown("""
**Pipeline**
1. Photo resized to 640x640 (as in training).
2. **Lesion detector**: YOLOv8-s, one class "lesion", trained on split-v2 CV folds 1-3, validated on fold 4.
   The test fold was not used.
3. **Masks**: SAM ViT-B with the box as prompt (ellipse fallback when the mask is poor).
4. **Features**: lesion and surrounding-skin crops -> frozen DINOv2-S / ConvNeXt-T embeddings; colour, texture
   (GWO-PSO), size, shape and colour-contrast features; photo context.
5. **Classifier**: Plan A context ensemble. Each lesion is labelled using *all lesions in the photo*
   (set transformer). Pre-registered test: accuracy 0.856, macro-F1 0.789 (5-seed ensemble 0.865 / 0.809).
   All-photo rotation: 0.817 / 0.761.

**Known limits**
- Blackhead and darkspot are the weakest labels (rotation F1 about 0.49 / 0.65).
- Tiny blackheads (< 16 px) are often missed or confused with nodules.
- The classifier was trained on hand-drawn boxes; detector boxes differ slightly, so app accuracy may be lower
  than the paper numbers.
- Trained on one dataset (597 source photos). Not validated for clinical use.
""")
