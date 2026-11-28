"""Step 7: deployment cost per backbone: parameters, fp32 size, CPU latency for one lesion crop (batch 1).

Usage: python s07_deploy.py
"""
import time

import pandas as pd
import timm
import torch

from s02_embed import BACKBONES
from s04_models import RES

torch.set_num_threads(4)
rows = []
x = torch.randn(1, 3, 224, 224)
for name, tid in BACKBONES.items():
    m = timm.create_model(tid, pretrained=False, num_classes=0).eval()
    n = sum(p.numel() for p in m.parameters())
    with torch.inference_mode():
        for _ in range(10):
            m(x)
        times = []
        for _ in range(50):
            t = time.perf_counter()
            m(x)
            times.append(time.perf_counter() - t)
    times.sort()
    rows.append({"backbone": name, "params_M": round(n / 1e6, 2), "size_MB_fp32": round(n * 4 / 2**20, 1),
                 "cpu_ms_median": round(1000 * times[len(times) // 2], 1)})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES / "deployment.csv", index=False)
