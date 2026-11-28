"""Step 16: copy the cleanlab-flagged training lesions (s08) into <repository>/flagged_photos for review.

Source images are only read and copied, never moved or modified.
  flagged_photos/original_photos/      untouched copies of every photo with >= 1 flagged lesion
  flagged_photos/annotated_photos/     same photos with flagged boxes drawn (red) + "given -> suggested"
  flagged_photos/crops/<given label>/  one crop per flagged lesion (3x box, min 96 px)
  flagged_photos/flagged_lesions.csv   one row per flagged lesion: photo, box, given, suggested, p_given
"""
import shutil
from pathlib import Path

import cv2
import pandas as pd

from common import OUT, ROOT

DST = ROOT / "flagged_photos"


def main():
    df = pd.read_csv(OUT / "diagnose" / "label_issues_cleanlab.csv", index_col=0)
    for sub in ("original_photos", "annotated_photos", "crops"):
        (DST / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for photo, g in df.groupby("image_path"):
        src = Path(photo)
        shutil.copy2(src, DST / "original_photos" / src.name)
        img = cv2.imread(str(src))
        ann = img.copy()
        H, W = img.shape[:2]
        for roi, r in g.iterrows():
            x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
            side = max(3 * max(x2 - x1, y2 - y1), 96)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            crop = img[max(cy - side // 2, 0):min(cy + side // 2, H), max(cx - side // 2, 0):min(cx + side // 2, W)].copy()
            cv2.rectangle(crop, (x1 - max(cx - side // 2, 0), y1 - max(cy - side // 2, 0)),
                          (x2 - max(cx - side // 2, 0), y2 - max(cy - side // 2, 0)), (0, 0, 255), 1)
            cdir = DST / "crops" / r.given
            cdir.mkdir(exist_ok=True)
            cname = f"{r.given}__suggest-{r.suggested}__roi{roi}__{src.stem[:40]}.jpg"
            cv2.imwrite(str(cdir / cname), crop)
            cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(ann, f"{r.given}->{r.suggested}", (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (0, 0, 255), 1)
            rows.append({"roi_index": roi, "photo": src.name, "source_path": photo, "x1": x1, "y1": y1, "x2": x2,
                         "y2": y2, "given_label": r.given, "suggested_label": r.suggested,
                         "p_given": round(r.p_given, 4), "crop_file": f"crops/{r.given}/{cname}"})
        cv2.imwrite(str(DST / "annotated_photos" / src.name), ann)
    out = pd.DataFrame(rows).sort_values(["given_label", "p_given"])
    out.to_csv(DST / "flagged_lesions.csv", index=False)
    print(f"{len(out)} flagged lesions from {df.image_path.nunique()} photos -> {DST}")
    print(out.groupby(["given_label", "suggested_label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
