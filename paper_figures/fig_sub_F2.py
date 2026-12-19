# -*- coding: utf-8 -*-
"""Figure 2 — 제출본 레이아웃 그대로, 2A 와 2D 만 R3 값으로 다시 그린다.

2B(fNIRS 지도·위치별 막대)와 2C(ch01 블록별)는 값이 바뀌지 않으므로
제출본 픽셀을 그대로 둔다. 패널 글자 A/B/C/D 와 패널 사이 여백도 건드리지 않는다.
"""
import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import fig_sub_common as K
import _f2bc
SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""   # "" 전체 크기판 · "_JMIR" 1200 px 판
# 배치(세로 늘림·글자 크기)는 1200 px 판 기준으로 한 번만 정한다 →
# 전체 크기판은 같은 배치를 더 높은 해상도로 그린 것이 된다.
INFO = K.set_layout("Figure_2", render_scale=None if SUFFIX else 1.0)
K.apply_font()

BANDS = ["Delta", "Theta", "Alpha", "Beta"]
HZ = {"Delta": "1–4 Hz", "Theta": "4–8 Hz", "Alpha": "8–12 Hz", "Beta": "12–30 Hz"}
cv = K.Canvas("Figure_2")

# ──────────────────────────── 2A ────────────────────────────
st = pd.read_excel("figures_R3/Figure_2A_R3.xlsx", "03_stats").set_index("band")
an = pd.read_excel("figures_R3/Figure_2A_R3.xlsx", "02_analysis")
vals = {b: an[an.band == b].shortform_dB.values.astype(float) for b in BANDS}
assert all(len(v) == 9 for v in vals.values()), "2A 는 9명이어야 한다"

fig = cv.region(0, 0, 800, 820)
ax = cv.axes(fig, 158, 790, 205, 660)
ax.set_xlim(-0.5495, 3.5530)
_lo = min(v.min() for v in vals.values()); _hi = max(v.max() for v in vals.values())
K.fit_ylim(ax, _lo, _hi, (-5.0083, 5.0083), [-4, -2, 0, 2, 4], "2A")
ax.axhline(0, color="#7A7A7A", lw=1.3, ls=(0, (2.2, 2.6)), zorder=1)
BW, OFF, COFF = 0.2425, 0.204, -0.232
NROWS = {}        # 대역마다 축 위 수치 줄 수 (게이트에서 같은지 확인)
for i, b in enumerate(BANDS):
    v = np.sort(vals[b]); P = float(st.loc[b, "P"])
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    xc = i + OFF
    filled = P < .05                       # 캡션: 보정 전 유의한 대역만 채운다
    ax.plot([xc, xc], [v.min(), q1], color=K.INK, lw=1.5, zorder=3)
    ax.plot([xc, xc], [q3, v.max()], color=K.INK, lw=1.5, zorder=3)
    ax.add_patch(Rectangle((xc - BW / 2, q1), BW, q3 - q1, zorder=4,
                           facecolor=(K.INK if filled else K.GREY_BOX),
                           edgecolor=K.INK, lw=1.5))
    ax.plot([xc - BW / 2, xc + BW / 2], [md, md], color=K.INK, lw=2.2, zorder=5)
    ax.plot([xc], [v.mean()], marker="D", ms=13, mfc="white", mec=K.INK, mew=1.6, zorder=6)
    ax.plot([i + COFF] * len(v), v, "o", ms=9.5, mfc="none", mec=K.INK, mew=1.5, zorder=3)
    # 축 위에 "평균 dB / P" 두 줄. 네 대역 모두 같은 줄 수·같은 서식으로 둔다
    # (q 는 캡션의 "all q≥.11" 로 충분하므로 패널에서 뺐다 — 2026-12-19 [C]).
    m = st.loc[b, "mean_dB"]
    rows = [("%.2f" % m).replace("-", "−"),
            "$P$=%s" % ("%.2f" % P).lstrip("0")]
    NROWS[b] = len(rows)
    for r, lab in enumerate(rows):              # 평균이 늘 맨 윗줄
        ax.text(xc, 1.175 - 0.083 * r, lab,
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=K.FM(20 if r == 0 else 19))
ax.set_xticks(range(4))
ax.set_xticklabels(BANDS, fontsize=K.FM(20))
ax.tick_params(labelsize=K.F(20), length=7, pad=7)
for i, b in enumerate(BANDS):        # 글자를 키우면 "12–30 Hz" 가 칸에 안 들어가 Hz 를 축 제목으로 뺀다
    ax.text(i, -0.075, HZ[b].replace(" Hz", ""), transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=K.F(18))
ax.set_xlabel("Frequency band (Hz)", fontsize=K.FM(20), labelpad=60)
ax.set_ylabel("Power vs baseline (dB)", fontsize=K.FM(21), labelpad=22)
K.bare(ax)
K.panel_letter(cv, fig, 45, 62, "A")
cv.paste(fig)
print("  2A  평균 %s · P %s" % (
    " ".join("%+.2f" % st.loc[b, "mean_dB"] for b in BANDS),
    " ".join("%.3f" % st.loc[b, "P"] for b in BANDS)))

# ──────────────────────────── 2D ────────────────────────────
d2 = pd.read_excel("figures_R3/Figure_2D_R3.xlsx", "02_analysis")


def exact_P(x):
    x = np.asarray(x, float); n = len(x); o = x.mean()
    s = np.array(list(itertools.product([1, -1], repeat=n)), float)
    return float((np.abs((s * x).mean(axis=1)) >= abs(o) - 1e-15).mean())


fig = cv.region(600, 830, 2320, 1520)
ax = cv.axes(fig, 700, 2300, 934, 1330)
ax.set_xlim(-1.005, 15.02)
_b = []
for _bd in BANDS:
    _t = d2[d2.band == _bd]
    for _v in ("V1", "V2"):
        _w = _t[_t.visit == _v].pivot(index="participant", columns="segment", values="dB")
        _m = _w.values.mean(0); _s = _w.values.std(0, ddof=1) / np.sqrt(len(_w))
        _b += list(_m - _s) + list(_m + _s)
K.fit_ylim(ax, min(_b), max(_b), (-4.808, 3.001), [-4, -3, -2, -1, 0, 1, 2, 3], "2D")
_y0, _y1 = ax.get_ylim()
# 대역 띠(아래 6.4%)를 자료가 가리지 않도록 아래를 더 넓힌다
_SBOT = 0.115
if (min(_b) - _y0) < _SBOT * (_y1 - _y0):
    _y0 = (min(_b) - _SBOT * _y1) / (1.0 - _SBOT)
    ax.set_ylim(_y0, _y1)
    print("    2D 아래 범위를 %.3f 로 넓힘 (Late 오차막대가 대역 띠를 가리지 않게)" % _y0)
ax.axhspan(_y0 + (_y1 - _y0) * 0.0042, _y0 + (_y1 - _y0) * 0.0635, color=K.STRIP, zorder=1, lw=0)
ax.axhline(0, color="#7A7A7A", lw=1.3, ls=(0, (1.6, 2.4)), zorder=2)
for s in (3, 7, 11):
    ax.axvline(s, color="#9A9A9A", lw=1.2, ls=(0, (5, 4)), zorder=1)
Ps = []
INK = []
for i, b in enumerate(BANDS):
    t = d2[d2.band == b]
    pv = {}
    for v, col, mk, ls in (("V1", K.NAVY, "o", "-"), ("V2", K.GREEN, "s", (0, (5, 3)))):
        g = t[t.visit == v]
        w = g.pivot(index="participant", columns="segment", values="dB")[["seg1", "seg2", "seg3"]]
        pv[v] = w
        m, se = w.values.mean(0), w.values.std(0, ddof=1) / np.sqrt(len(w))
        x = np.arange(3) + 4 * i
        for k in range(3):                      # 자료가 차지한 자리 기록
            INK.append((x[k], m[k] - se[k])); INK.append((x[k], m[k] + se[k]))
        for k in range(2):                      # 잇는 선 위도 자리로 본다
            for f in np.linspace(0, 1, 21):
                INK.append((x[k] + f, m[k] + f * (m[k + 1] - m[k])))
        ax.errorbar(x, m, yerr=se, color=col, marker=mk, ms=12, lw=2.3, ls=ls,
                    capsize=6, capthick=2.0, elinewidth=2.0, mec=col, mfc=col, zorder=4)
    both = sorted(set(pv["V1"].index) & set(pv["V2"].index))
    a1 = pv["V1"].loc[both].values; a2 = pv["V2"].loc[both].values
    P = exact_P((a2[:, 2] - a2[:, 0]) - (a1[:, 2] - a1[:, 0])); Ps.append((b, len(both), P))
    star = " *" if P < .05 else ""
    ax.text(4 * i + 1, 1.035, "$P$=%s%s" % (("%.3f" % P).lstrip("0"), star),
            transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=K.FM(19))
    ax.text(4 * i + 1, _y0 + (_y1 - _y0) * 0.0338, "%s   %s" % (b, HZ[b]), ha="center", va="center", fontsize=K.FM(20))
ax.set_xticks([4 * i + j for i in range(4) for j in range(3)])
ax.set_xticklabels(["Early", "Middle", "Late"] * 4, fontsize=K.FM(19),
                   rotation=45, ha="right", rotation_mode="anchor")
ax.tick_params(labelsize=K.F(20), length=7, pad=7)
ax.set_ylabel("Power change (dB)", fontsize=K.FM(21), labelpad=22)
K.bare(ax)
h1, = ax.plot([], [], "-o", color=K.NAVY, ms=12, lw=2.3, label="Visit 1")
h2, = ax.plot([], [], marker="s", color=K.GREEN, ms=12, lw=2.3, ls=(0, (5, 3)), label="Visit 2")
# 범례는 축 밖 — 눈금 라벨 아래 가운데에 가로 한 줄로 둔다 (2026-12-19 [C]).
lg = ax.legend(handles=[h1, h2], loc="upper center", bbox_to_anchor=(0.5, -0.225),
               ncol=2, frameon=False, fontsize=K.F(19), handlelength=2.4,
               columnspacing=2.6, borderpad=0.0)
fig.canvas.draw()
_bb = lg.get_window_extent().transformed(ax.transAxes.inverted())
_outside = bool(_bb.y1 <= 0.0)
K.EXTRA["2D_legend"] = {"bbox_axes": [round(v, 4) for v in
                                      (_bb.x0, _bb.y0, _bb.x1, _bb.y1)],
                        "outside_axes": _outside}
print("  2D 범례 축 밖 아래 가운데 (축 비율 y %.3f~%.3f) · 자료 영역 침범 %s"
      % (_bb.y0, _bb.y1, "없음" if _outside else "있음!"))
assert _outside, "2D 범례가 축 안에 있다"
K.EXTRA["2A_rows"] = dict(NROWS)
K.panel_letter(cv, fig, 660, 895, "D")
cv.paste(fig)
print("  2D  상호작용 " + " · ".join("%s n=%d P=%.4f" % x for x in Ps))

# ── 2B 아래쪽(막대·t 라벨·컬러바 글자) · 2C(개인 값 겹친 막대) ──
V, m, se, tv = _f2bc.ch01()
fig = cv.region(800, 310, 2320, 838)
_f2bc.panel_B(cv, fig, V, m, se, tv)
cv.paste(fig)
# 뇌 지도 띠는 제출본 래스터 — 0.88 배로 줄여 오른쪽에 컬러바 자리를 낸다.
_mx, _my0, _my1 = cv.paste_raster(*_f2bc.MAP_CROP, sc=_f2bc.MAP_SC, at=_f2bc.MAP_X0)
fig = cv.region(800, 36, 2320, 142)
_f2bc.panel_B_titles(cv, fig)
K.panel_letter(cv, fig, 806, 62, "B")
cv.paste(fig)
fig = cv.region_abs(2120, _my0 - 30, 2320, _my1 + 30)
_f2bc.panel_B_cbar(cv, fig, _my0, _my1)
cv.paste(fig)
fig = cv.region(0, 830, 650, 1520)
NOUT, NYL, NREF = _f2bc.panel_C(cv, fig, V, m, se)
K.panel_letter(cv, fig, 20, 903, "C")
cv.paste(fig)

_ck = cv.dump_checks("Figure_2")
p = cv.save("Figure_2_R3%s.png" % SUFFIX)
if SUFFIX:
    K.compare("Figure_2", p, K.OUT + "/compare_Figure_2_JMIR.png",
              ref_path=K.OUT + "/Figure_2_R3.png")
else:
    K.compare("Figure_2", p, K.OUT + "/compare_Figure_2.png")

