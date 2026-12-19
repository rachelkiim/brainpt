# -*- coding: utf-8 -*-
"""Figure 4 — 제출본 레이아웃 그대로, 값만 R3 로 바꾼다.

A: 이론 기반 4쌍 wPLI (기저선·숏폼·BrainPT·과제), 대역별 3단
B: 91쌍 전체 — 글래스 브레인 네트워크 + 14×14 행렬, 조건 3 × 대역 3
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import mne
from nilearn import plotting
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import fig_sub_common as K
SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""   # "" 전체 크기판 · "_JMIR" 1200 px 판
# 배치(세로 늘림·글자 크기)는 1200 px 판 기준으로 한 번만 정한다 →
# 전체 크기판은 같은 배치를 더 높은 해상도로 그린 것이 된다.
INFO = K.set_layout("Figure_4", render_scale=None if SUFFIX else 1.0)
K.apply_font()
mne.set_log_level("ERROR")

BANDS = ["Theta", "Alpha", "Beta"]
ORDER = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
CONDS = [("baseline", "#3C5488", "#8491B4", "Baseline"),
         ("shortform", "#3C5488", "#8491B4", "Short-\nform"),
         ("brainpt", "#00A087", "#B8E5DE", "BrainPT"),
         ("task", "#E64B35", "#F8CDC7", "Task")]
LINE, RIBBON = "#34414E", "#E4E7EF"
cv = K.Canvas("Figure_4")

# ───────────── 4A 자료: 절대 wPLI (기저선 포함) ─────────────
# 기저선은 역산하지 않고 원 자료의 baseline 조건을 그대로 쓴다.
PAIRS4 = ["AF3-P7", "F3-P7", "P8-F4", "P8-AF4"]
src = pd.read_csv("recompute_conn_R3_v2.csv")
src = src[(src.visit == "V1") & (src.pair.isin(PAIRS4)) & (src.band.isin(BANDS))]
raw = pd.read_excel("figures_R3/Figure_4A_R3.xlsx", "01_raw")
# 게이트: 워크북(비기저선)과 원 자료가 같은 값인지 확인한다
chk = raw.merge(src, on=["participant", "condition", "pair", "band"], suffixes=("_wb", "_src"))
assert len(chk) == len(raw), "워크북 행이 원 자료와 짝이 맞지 않는다 (%d vs %d)" % (len(chk), len(raw))
assert (chk.wpli_wb - chk.wpli_src).abs().max() < 2e-6, "워크북과 원 자료 wPLI 불일치"
print("  4A 게이트: 워크북 %d행이 원 자료와 일치 (최대차 %.2g)"
      % (len(chk), (chk.wpli_wb - chk.wpli_src).abs().max()))
per = src.groupby(["participant", "condition", "band"]).wpli.mean().reset_index()
_n = per.groupby(["condition", "band"]).participant.nunique()
print("  4A 조건별 n: %s" % dict(_n.groupby(level=0).max()))

# ───────────── 4A 그리기 ─────────────
fig = cv.region(0, 0, 500, 1240)
YBOX = {"Theta": (75, 359), "Alpha": (485, 770), "Beta": (896, 1181)}
YREF = {"Theta": ((0.052, 0.405), [0.1, 0.2, 0.3, 0.4]),
        "Alpha": ((0.052, 0.405), [0.1, 0.2, 0.3, 0.4]),
        "Beta": ((0.045, 0.258), [0.05, 0.10, 0.15, 0.20, 0.25])}
rng = np.random.RandomState(3)
# 세로로 늘린 만큼 세 줄을 고르게 나눈다 — 돌린 x 라벨이 다음 줄 제목과 겹치지 않게
ROWH = (K.Y(1240) - 56) / 3.0
AXL = 185              # 글자를 키운 y 제목·눈금 자리
for bi, b in enumerate(BANDS):
    TOP = 56 + bi * ROWH
    T, B = TOP + 70, TOP + 70 + ROWH * 0.605
    ax = cv.axes_abs(fig, AXL, 488, T, B)
    ax.set_xlim(-0.355, 3.336)
    t = per[per.band == b]
    M, LO, HI, SC = [], [], [], []
    for c, _, _, _ in CONDS:
        v = t[t.condition == c].wpli.values.astype(float)
        m = v.mean(); h = v.std(ddof=1) / np.sqrt(len(v)) * stats.t.ppf(.975, len(v) - 1)
        M.append(m); LO.append(m - h); HI.append(m + h); SC.append(v)
    lo_all = min(min(v.min() for v in SC), min(LO))
    hi_all = max(max(v.max() for v in SC), max(HI))
    K.fit_ylim(ax, lo_all, hi_all, YREF[b][0], YREF[b][1], "4A %s" % b)
    x = np.arange(4)
    ax.fill_between(x, LO, HI, color=RIBBON, zorder=1, lw=0)
    ax.plot(x, M, "-", color=LINE, lw=2.6, zorder=3)
    for i, (c, dark, light, _) in enumerate(CONDS):
        ax.plot(i + rng.uniform(-0.085, 0.085, len(SC[i])), SC[i], "o", ms=5.6,
                color=light, mec="none", alpha=0.95, zorder=2)
        ax.plot([i], [M[i]], "o", ms=14, color=dark, mec="none", zorder=4)
    # 글자를 키우면 네 조건 이름이 한 줄에 안 들어가 45도로 돌린다
    ax.set_xticks(x)
    ax.set_xticklabels([c[3].replace("\n", "") for c in CONDS], fontsize=K.FM(14),
                       rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(labelsize=K.F(13), length=5, pad=3)
    ax.set_ylabel("wPLI, four prespecified\nfrontoparietal pairs", fontsize=K.FM(12.5),
                  labelpad=6, linespacing=1.25)
    K.bare(ax)
    # 글자를 키우면 대역 이름과 부제가 한 줄에 안 들어가 두 줄로 나눈다
    fx, fy = cv.fx(fig, AXL, TOP + 8, stretched=True)
    fig.text(fx, fy, b, fontsize=K.FM(19), fontweight="bold", ha="left", va="center")
    fx, fy = cv.fx(fig, AXL, TOP + 48, stretched=True)
    fig.text(fx, fy, "BrainPT − Short-form", fontsize=K.FM(12.5), color="#555555",
             ha="left", va="center")
    print("  4A %-6s %s" % (b, "  ".join("%s %.3f" % (c[0][:4], m) for c, m in zip(CONDS, M))))
K.panel_letter(cv, fig, 6, 46, "A")
cv.paste(fig)

# ───────────── 4B ─────────────
d4 = pd.read_excel("figures_R3/Figure_4B_R3.xlsx", "02_analysis")
pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
XYZ = np.array([pos[c] for c in ORDER]) * 1000.0 * 0.78
IDX = {c: i for i, c in enumerate(ORDER)}
CLIP, CMAP = 0.10, plt.get_cmap("RdBu_r")
ROWY = {"Theta": (108, 293), "Alpha": (529, 712), "Beta": (939, 1123)}
COLX = [(550, 693, 702, 886), (938, 1082, 1091, 1275), (1328, 1470, 1479, 1663)]
CNT_Y = {"Theta": 306, "Alpha": 725, "Beta": 1136}
CTITLE = ["Short-form", "BrainPT", "Task"]

fig = cv.region(500, 0, 1672, 1240)
counts = {}
for b in BANDS:
    T, B = ROWY[b]
    for j, (cond, (bx0, bx1, mx0, mx1)) in enumerate(zip(["shortform", "brainpt", "task"], COLX)):
        t = d4[(d4.condition == cond) & (d4.band == b)]
        assert len(t) == 91, (b, cond, len(t))
        A = np.zeros((14, 14))
        for _, r in t.iterrows():
            u, v = r["pair"].split("-")
            A[IDX[u], IDX[v]] = A[IDX[v], IDX[u]] = r["mean_vs_baseline"]
        n_inc = int((t.mean_vs_baseline > 0).sum()); counts[(b, cond)] = n_inc
        axb = cv.axes(fig, bx0, bx1, T, B, keep_aspect=True)
        plotting.plot_connectome(A, XYZ, display_mode="z", axes=axb, node_size=6,
                                 node_color="#555555", edge_cmap=CMAP,
                                 edge_vmin=-CLIP, edge_vmax=CLIP, colorbar=False,
                                 annotate=False, edge_threshold=None, alpha=0.35)
        axm = cv.axes(fig, mx0, mx1, T, B, keep_aspect=True)
        Am = np.ma.masked_where(np.eye(14, dtype=bool), A)
        axm.imshow(Am, cmap=CMAP, vmin=-CLIP, vmax=CLIP, interpolation="nearest")
        axm.set_xticks([]); axm.set_yticks([])
        for s in axm.spines.values():
            s.set_color("#AAAAAA"); s.set_linewidth(1.0)
        _cb = K.Y((T + B) / 2.0) + (B - T) / 2.0 + 34      # 비율을 지킨 칸의 아래쪽
        fx, fy = cv.fx(fig, (bx0 + mx1) / 2.0, _cb, stretched=True)
        fig.text(fx, fy, "%d/91 increased" % n_inc, fontsize=K.F(11), ha="center", va="center")
        if b == "Theta":
            fx, fy = cv.fx(fig, (bx0 + mx1) / 2.0, K.Y(108) - 46, stretched=True)
            fig.text(fx, fy, CTITLE[j], fontsize=K.FM(16), fontweight="bold",
                     ha="center", va="center")
cax = cv.axes(fig, 900, 1290, 1186, 1206)
cax.imshow(np.linspace(-CLIP, CLIP, 256).reshape(1, -1), aspect="auto", cmap=CMAP,
           extent=[-CLIP, CLIP, 0, 1], vmin=-CLIP, vmax=CLIP)
cax.set_yticks([]); cax.set_xlim(-CLIP, CLIP)
cax.set_xticks([-0.10, -0.05, 0, 0.05, 0.10])
cax.set_xticklabels(["−0.10", "−0.05", "0", "+0.05", "+0.10"], fontsize=K.F(12))
cax.tick_params(length=4, pad=4)
for s in cax.spines.values():
    s.set_visible(False)
fx, fy = cv.fx(fig, 1095, 1160)
fig.text(fx, fy, "Δ wPLI vs baseline", fontsize=K.FM(12.5), ha="center", va="center")
K.panel_letter(cv, fig, 523, 44, "B")
cv.paste(fig)
print("  4B 증가 쌍 " + " · ".join(
    "%s %s" % (b, "/".join(str(counts[(b, c)]) for c in ("shortform", "brainpt", "task")))
    for b in BANDS))

_ck = cv.dump_checks("Figure_4")
p = cv.save("Figure_4_R3%s.png" % SUFFIX)
if SUFFIX:
    K.compare("Figure_4", p, K.OUT + "/compare_Figure_4_JMIR.png",
              ref_path=K.OUT + "/Figure_4_R3.png")
else:
    K.compare("Figure_4", p, K.OUT + "/compare_Figure_4.png")

