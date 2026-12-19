# -*- coding: utf-8 -*-
"""JMIR 규정 확인: 크기·용량·투명도, 그리고 가장 작은 글자의 픽셀 높이.

바닥값 (2026-12-19 상향, [C] 요청 — 웹 화면에서 약 0.6배로 줄어 보이기 때문):
  작은 글자(눈금·개수·t 라벨·컬러바 숫자·범례)  14 px 이상
  축 제목·조건/대역 이름·P 라벨                16 px 이상
  패널 문자(A·B·C·D)                          22 px 이상
"""
import os
import io
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import fig_sub_common as K

OUT = K.OUT
FIGS = ["Figure_2", "Figure_3", "Figure_4"]
# 그림마다 있어야 할 패널 문자 (2026-12-19 [C] 요청으로 게이트에 추가)
LETTERS = {"Figure_2": ["A", "B", "C", "D"],
           "Figure_3": ["A", "B", "C"],
           "Figure_4": ["A", "B"]}
# 새로 그리지 않고 제출본 래스터를 그대로 줄인 글자 (제출본 픽셀 높이)
RASTER = {
    "Figure_2": [],   # 2B 제목·t 라벨·컬러바 글자까지 모두 다시 그렸다
    "Figure_3": [],   # 아래 범례도 다시 그렸다
    "Figure_4": [],
}
print("  JMIR 규정 확인")
print("  " + "-" * 74)
for name in FIGS:
    p = os.path.join(OUT, "%s_R3_JMIR.png" % name)
    im = Image.open(p)
    arr = np.array(im)
    mb = os.path.getsize(p) / 1048576.0
    ok_size = max(im.size) <= 1200
    alpha = (im.mode in ("RGBA", "LA")) or ("transparency" in im.info)
    white = int((arr.reshape(-1, arr.shape[-1]) == 255).all(axis=1).sum())
    print("  %-10s %dx%-4d  %.2f MB  %s  모드 %s %s"
          % (name, im.size[0], im.size[1], mb,
             "1200 px 이하 OK" if ok_size else "크기 초과!",
             im.mode, "투명 채널 없음" if not alpha else "투명 채널 있음!"))
    assert ok_size and mb < 5.0 and not alpha, name
    # 새로 그린 글자: 세 단계 바닥값이 보장하는 높이
    K.set_layout(name)
    s = K.LS
    for lab, pt, want, fn in (("작은 글자", K.MIN_SMALL, K.PX_SMALL, "small"),
                              ("축·조건 이름", K.MIN_MED, K.PX_MED, "med"),
                              ("패널 문자", K.MIN_PANEL, K.PX_PANEL, "panel")):
        got = K.ink_px(1, fn)
        print("       %-12s 바닥값 %5.1f pt → %4.1f px  (기준 %.0f px) %s"
              % (lab, pt, got, want, "OK" if got >= want - 0.05 else "미달!"))
        assert got >= want - 0.05, (name, lab)
    # 패널 문자 개수 · 글자끼리 겹침 (그리는 동안 기록한 값을 읽는다)
    with io.open(os.path.join("figures_R3", "_checks_%s.json" % name),
                 encoding="utf-8") as f:
        ck = json.load(f)
    want = LETTERS[name]
    got = ck["panel_letters"]
    print("       패널 문자    %-18s (있어야 할 것 %s) %s"
          % (" ".join(sorted(got)), " ".join(want),
             "OK" if sorted(got) == want else "다름!"))
    assert sorted(got) == want, (name, got, want)
    assert len(got) == len(set(got)), (name, "패널 문자 중복", got)
    # 하이픈을 마이너스 자리에 쓴 글자 (2026-12-19 [C] 4번)
    hy = ck.get("hyphens", [])
    print("       마이너스 자리 하이픈 %d개 %s" % (len(hy), "OK" if not hy else hy))
    assert not hy, (name, hy)
    ex = ck.get("extra", {})
    if "2A_rows" in ex:          # 2번: 네 대역 모두 같은 줄 수
        nr = ex["2A_rows"]
        print("       2A 수치 줄 수 %s %s"
              % (nr, "OK" if len(set(nr.values())) == 1 else "대역마다 다름!"))
        assert len(set(nr.values())) == 1, (name, nr)
    if "2D_legend" in ex:        # 3번: 범례가 축 밖에 있는지
        lg = ex["2D_legend"]
        print("       2D 범례 축 밖 %s (축 비율 y %.3f~%.3f)"
              % ("OK" if lg["outside_axes"] else "아님!",
                 lg["bbox_axes"][1], lg["bbox_axes"][3]))
        assert lg["outside_axes"], name
    if "topo" in ex:             # 1번: 완성된 PNG 에서 지형도 값을 되재서 확인
        tp = ex["topo"]
        cm = plt.get_cmap("turbo")
        lut = (np.asarray([cm(i / 255.0)[:3] for i in range(256)]) * 255.0)
        rgb = np.asarray(im.convert("RGB"), float)
        v0, v1 = tp["vlim"]
        yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
        flat = rgb.reshape(-1, 3)
        dist = np.abs(flat[:, None, :] - lut[None, :, :]).sum(axis=2)
        idx = dist.argmin(axis=1).reshape(rgb.shape[:2])
        near = (dist.min(axis=1).reshape(rgb.shape[:2]) < 10.0)
        # 전극점·머리선과 색이 섞인 가장자리 화소는 뺀다 (1겹 깎아낸다)
        core = near.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                core &= np.roll(np.roll(near, dy, 0), dx, 1)
        for bi, bnd in enumerate(("Delta", "Theta", "Alpha", "Beta")):
            cx, cy, r = tp["cx"][bi] * s, tp["cy"] * s, tp["r"] * s
            disc = (((xx - cx) ** 2 + (yy - cy) ** 2) <= (0.90 * r) ** 2) & core
            val = v0 + (v1 - v0) * (idx[disc] / 255.0)
            blo, bhi = tp["range"][bnd]
            tol = (v1 - v0) / 255.0 * 2.0      # 색 단계 두 칸만큼은 눈감아 준다
            ok = (val.min() >= blo - tol) and (val.max() <= bhi + tol)
            print("       지형도 %-5s 화소값 %+.2f~%+.2f  (전극값 %+.2f~%+.2f, 화소 %d개) %s"
                  % (bnd, val.min(), val.max(), blo, bhi, disc.sum(),
                     "OK" if ok else "범위 밖!"))
            assert ok, (name, bnd, val.min(), val.max(), blo, bhi)
    npx = ck["text_overlap_px"]
    print("       글자끼리 겹침 %d px %s" % (npx, "OK" if npx == 0 else "← 겹침!"))
    if npx:
        for u, v, n in ck["text_overlap_pairs"][:10]:
            print("          %5d px  %r  %r" % (n, u, v))
    assert npx == 0, (name, npx)
    # 제출본 래스터를 줄인 글자
    g = np.array(Image.open(os.path.join(K.REF, "submitted_%s.png" % name)).convert("L"))
    for lab, box in RASTER[name]:
        if box is None:
            continue
        m = (g[box[1]:box[3], box[0]:box[2]] < 160)
        ys = np.where(m.any(axis=1))[0]
        h = (ys.max() - ys.min() + 1) * s
        print("       래스터 글자 %-26s %.1f px  %s" % (lab, h, "OK" if h >= 14 else "14 px 미만!"))
        assert h >= 14, (name, lab)
print("  " + "-" * 74)
print("  세 그림 모두 1200 px 이하 · 5 MB 미만 · 불투명 · 가장 작은 글자 14 px 이상")
print("  패널 문자 개수 맞음 · 글자끼리 겹친 화소 0 · 마이너스 자리 하이픈 없음")
print("  지형도 화소값은 그 대역 전극값 범위 안 · 2A 네 대역 줄 수 같음 · 2D 범례 축 밖")
