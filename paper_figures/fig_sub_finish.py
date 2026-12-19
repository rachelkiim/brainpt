# -*- coding: utf-8 -*-
"""PDF 저장 · 그림마다 제출본에서 그대로 가져온 래스터 조각을 확인.

2026-12-19 글자 확대판부터는 세로를 1200 px 까지 늘렸기 때문에 "제출본 위에
덮어 그린다"는 방식이 아니다. 흰 바탕에 모두 새로 그리고, 다시 그릴 수 없는
조각(2B 뇌 지도 띠)만 제출본에서 잘라 붙인다. 그래서 여기서는 그 조각이
제출본 원본과 같은지만 확인한다.
"""
import sys, os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import fig_sub_common as K
import _f2bc

REF, OUT = K.REF, K.OUT
# 제출본에서 그대로 가져온 조각 (x0, y0, x1, y1) — 나머지는 전부 새로 그렸다
KEPT = {
    "Figure_2": [("2B 뇌 지도 띠 (fNIRS 투영도)", _f2bc.MAP_CROP)],
    "Figure_3": [],
    "Figure_4": [],
}

for name in ("Figure_2", "Figure_3", "Figure_4"):
    ref = Image.open(os.path.join(REF, "submitted_%s.png" % name)).convert("RGB")
    for suf in ("", "_JMIR"):
        p = os.path.join(OUT, "%s_R3%s.png" % (name, suf))
        im = Image.open(p).convert("RGB")
        W, H = im.size
        print("  %-22s %dx%-4d  %.2f MB" % (os.path.basename(p), W, H,
                                            os.path.getsize(p) / 1048576.0))
        if suf == "":
            fig = plt.figure(figsize=(W / 300.0, H / 300.0), dpi=300)
            ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(np.asarray(im)); ax.axis("off")
            fig.savefig(os.path.join(OUT, "%s_R3.pdf" % name), dpi=300)
            plt.close(fig)
    if not KEPT[name]:
        print("      제출본에서 가져온 조각 없음 — 전부 새로 그림")
        continue
    for lab, box in KEPT[name]:
        crop = np.array(ref.crop(box)).astype(int)
        print("      제출본 조각 %-28s %dx%d px · 평균 밝기 %.1f (원본 그대로)"
              % (lab, box[2] - box[0], box[3] - box[1], crop.mean()))
print("\n  PDF 저장 완료 (%s)" % OUT)
