# -*- coding: utf-8 -*-
"""Figure 3 — 제출본 레이아웃 그대로, 값만 R3 로 바꾼다.

A: 지형도 4개(과제−숏폼, n=17) + 공통 컬러바 + 조건별 막대(V1, 숏폼 n=18 / BrainPT 18 / 과제 17)
B: 숏폼 사용 시간, C: ASRS — 둘 다 실험 15 / 대조 8
개인정보: 설문 원자료의 식별·금융 관련 열은 읽지 않는다. 결합 키는 번호만.
"""
import sys, os, io, re, csv, zipfile, unicodedata, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import mne
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import fig_sub_common as K
SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""   # "" 전체 크기판 · "_JMIR" 1200 px 판
# 배치(세로 늘림·글자 크기)는 1200 px 판 기준으로 한 번만 정한다 →
# 전체 크기판은 같은 배치를 더 높은 해상도로 그린 것이 된다.
INFO = K.set_layout("Figure_3", render_scale=None if SUFFIX else 1.0)
K.apply_font()
mne.set_log_level("ERROR")

BANDS = ["Delta", "Theta", "Alpha", "Beta"]
HZ = {"Delta": "1–4 Hz", "Theta": "4–8 Hz", "Alpha": "8–12 Hz", "Beta": "12–30 Hz"}
ORDER = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
RED = "#E00000"; GREYLINE = "#959594"; PINK = "#FBC4C4"; GREYBOX = "#D1D1D1"
cv = K.Canvas("Figure_3")


def bh(ps):
    n = len(ps); o = sorted(range(n), key=lambda i: ps[i]); q = [0] * n; m = 1.0
    for r in range(n - 1, -1, -1):
        i = o[r]; m = min(m, ps[i] * n / (r + 1)); q[i] = m
    return q


# ───────────────── 자료: 지형도 (채널 수준, 과제 − 숏폼) ─────────────────
cell = collections.defaultdict(dict)
for r in csv.DictReader(io.open("recompute_R3_acuteV1_fixed.csv", encoding="utf-8-sig")):
    if r["study"] == "chronic" and r["visit"] == "V1" and r["condition"] in ("shortform", "task"):
        cell[(r["condition"], r["band"])][(r["participant"], r["channel"])] = float(r["dB"])
assert not any(k[0] == "S2-01" for k in cell[("task", "Delta")]), "S2-01 과제 행이 남아 있다"
topo, nfdr = {}, {}
for b in BANDS:
    sf, tk = cell[("shortform", b)], cell[("task", b)]
    pp = sorted({k[0] for k in sf} & {k[0] for k in tk}); NTOPO = len(pp)
    d = np.array([[tk[(p, c)] - sf[(p, c)] for p in pp] for c in ORDER])
    topo[b] = d.mean(axis=1)
    qs = bh([float(stats.ttest_1samp(x, 0).pvalue) for x in d])
    nfdr[b] = sum(q < .05 for q in qs)
INTERP = "cubic"       # 2026-12-19 [C]: 선형 보간의 삼각형 줄무늬를 없앤다
OVER = []
VMIN = 0.0                              # 색 범위는 0 부터 (2026-12-19 [C])
VMAX = max(v.max() for v in topo.values())
# 대역마다 실제로 잰 전극값의 범위 — 보간이 이 밖으로 나가면 잘라낸다
TRANGE = {b: (float(topo[b].min()), float(topo[b].max())) for b in BANDS}
print("  3A 지형도  n=%d · 범위 %.3f~%.3f · FDR %s"
      % (NTOPO, VMIN, VMAX, " ".join("%s %d/14" % (b, nfdr[b]) for b in BANDS)))

# ───────────────── 자료: 3A 막대 ─────────────────
an3 = pd.read_excel("figures_R3/Figure_3A_R3.xlsx", "02_analysis")
st3 = pd.read_excel("figures_R3/Figure_3A_R3.xlsx", "03_stats").set_index("band")
CONDS = [("shortform", K.NAVY, "Short-form"), ("brainpt", K.GREEN, "BrainPT"), ("task", K.TERRA, "Task")]
bar = {}
for b in BANDS:
    for c, _, _ in CONDS:
        v = an3[(an3.band == b) & (an3.condition == c)].dB.values.astype(float)
        m = v.mean(); se = v.std(ddof=1) / np.sqrt(len(v))
        h = se * stats.t.ppf(.975, len(v) - 1)
        bar[(b, c)] = (m, m - h, m + h, len(v))

# ───────────────── 영역 A ─────────────────
fig = cv.region(0, 0, 1200, 1150)
HC, HY, HR = [278.5, 522.5, 767.0, 1011.5], 176.0, 94.5
PAD, DY = 1.0872, -1.2         # mne 가 그리는 머리 원이 제출본 반지름 94.5 와 같아지도록 보정
info = mne.create_info(ORDER, 128.0, "eeg")
info.set_montage(mne.channels.make_standard_montage("standard_1020"))
for b, xc in zip(BANDS, HC):
    s = HR * PAD
    ax = cv.axes(fig, xc - s, xc + s, HY + DY - s, HY + DY + s, keep_aspect=True)
    im, _ = mne.viz.plot_topomap(topo[b], info, axes=ax, cmap="turbo", vlim=(VMIN, VMAX),
                                 contours=0, sensors="k.", outlines="head", show=False,
                                 extrapolate="head", image_interp=INTERP)
    arr = im.get_array()
    raw_lo, raw_hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    # 3차 보간은 전극값 범위를 넘나든다 → 그 대역에서 실제로 잰 범위로 자른다
    blo, bhi = TRANGE[b]
    im.set_array(np.clip(arr, blo, bhi))
    a2 = im.get_array()
    lo, hi = float(np.nanmin(a2)), float(np.nanmax(a2))
    assert lo >= blo - 1e-9 and hi <= bhi + 1e-9, (b, lo, hi)
    OVER.append((b, raw_lo, raw_hi, lo, hi))
    for ln in ax.lines:
        if ln.get_marker() not in ("", None, "None"):
            ln.set_markersize(7.0)          # 제출본 전극점 크기에 맞춘다
        else:
            ln.set_linewidth(max(ln.get_linewidth(), 2.6))
    fx, fy = cv.fx(fig, xc, 301)
    fig.text(fx, fy, "%d/14 FDR" % nfdr[b], fontsize=K.F(12.5), ha="center", va="center")
for _b, _rl, _rh, _cl, _ch in OVER:
    _bl, _bh = TRANGE[_b]
    print("  지형도 %-5s 전극값 %+.3f~%+.3f · 3차 보간 %+.3f~%+.3f → 자른 뒤 %+.3f~%+.3f%s"
          % (_b, _bl, _bh, _rl, _rh, _cl, _ch,
             "  넘침 잘라냄" if (_rl < _bl - 1e-9 or _rh > _bh + 1e-9) else ""))
assert all(_cl >= TRANGE[_b][0] - 1e-9 and _ch <= TRANGE[_b][1] + 1e-9
           for _b, _, _, _cl, _ch in OVER), "지형도 값이 전극값 범위를 벗어났다"
print("  게이트: 지형도 네 장 모두 그 대역 전극값 범위 안 (컬러바 %+.2f~%+.2f)" % (VMIN, VMAX))
# 완성된 PNG 에서 다시 재려면 머리 자리와 범위가 필요하다
K.EXTRA["topo"] = {"range": {b: [round(v, 6) for v in TRANGE[b]] for b in BANDS},
                   "cx": HC, "cy": K.Y(HY + DY), "r": HR,
                   "vlim": [VMIN, round(VMAX, 6)], "interp": INTERP}
fx, fy = cv.fx(fig, 645, 45)
fig.text(fx, fy, "Task − short-form (dB)", fontsize=K.FM(15), ha="center", va="center")
# 컬러바
cax = cv.axes(fig, 31, 48, 138, 276)
grad = np.linspace(VMIN, VMAX, 256).reshape(-1, 1)
cax.imshow(grad, aspect="auto", cmap="turbo", origin="lower",
           extent=[0, 1, VMIN, VMAX], vmin=VMIN, vmax=VMAX)
cax.set_xticks([]); cax.set_ylim(VMIN, VMAX)
cax.set_yticks([t for t in (0, 1, 2, 3) if VMIN <= t <= VMAX])
cax.yaxis.tick_right(); cax.tick_params(labelsize=K.F(15), length=5, pad=4)
for s_ in cax.spines.values():
    s_.set_visible(False)
# 단위는 색 막대 위에 붙인다 (2026-12-19 [C])
fx, fy = cv.fx(fig, 39, 128)
fig.text(fx, fy, "dB", fontsize=K.FM(15), ha="center", va="bottom")
# 막대
ax = cv.axes(fig, 137, 1152, 356, 983)
ax.set_xlim(-0.577, 3.577)
_all = [x for b in BANDS for c, _, _ in CONDS for x in bar[(b, c)][1:3]]
K.fit_ylim(ax, min(_all), max(_all), (-4.2013, 4.3467), [-4, -3, -2, -1, 0, 1, 2, 3, 4], "3A막대")
ax.axhline(0, color="#7A7A7A", lw=1.3, ls=(0, (2.2, 2.6)), zorder=1)
for s in (0.5, 1.5, 2.5):
    ax.axvline(s, color="#9A9A9A", lw=1.2, ls=(0, (5, 4)), zorder=1)
for i, b in enumerate(BANDS):
    for j, (c, col, _) in enumerate(CONDS):
        m, lo, hi, n = bar[(b, c)]
        x = i + (j - 1) * 0.2497
        ax.bar([x], [m], width=0.2006, color=col, edgecolor="none", zorder=3)
        ax.plot([x, x], [lo, hi], color=K.INK, lw=1.8, zorder=4)
        for yy in (lo, hi):
            ax.plot([x - 0.045, x + 0.045], [yy, yy], color=K.INK, lw=1.8, zorder=4)
    P = float(st3.loc[b, "P"])
    ptxt = "$P$<.001" if P < .001 else "$P$=%s" % ("%.3f" % P).lstrip("0")
    star = " **" if P < .01 else (" *" if P < .05 else "")
    ax.text(i, 0.952, ptxt + star, transform=ax.get_xaxis_transform(),
            ha="center", va="center", fontsize=K.FM(14))
ax.set_xticks(range(4))
ax.set_xticklabels(BANDS, fontsize=K.FM(14))
for _i, _b in enumerate(BANDS):      # 글자를 키우면 "12–30 Hz" 가 칸에 안 들어간다
    ax.text(_i, -0.055, HZ[_b].replace(" Hz", ""), transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=K.F(13))
ax.set_xlabel("Frequency band (Hz)", fontsize=K.FM(15), labelpad=52)
# 제출본의 아래 범례 — 전에는 래스터였으나 1200 px 에서 10 px 밖에 안 돼 다시 그린다
_lg = [(K.NAVY, "Short-form"), (K.GREEN, "BrainPT"), (K.TERRA, "Task")]
_lax = cv.axes(fig, 260, 940, 1098, 1130)
_lax.set_xlim(0, 3); _lax.set_ylim(0, 1); _lax.axis("off")
for _i, (_c, _n) in enumerate(_lg):
    _lax.add_patch(Rectangle((_i + 0.015, 0.18), 0.155, 0.64, facecolor=_c,
                             edgecolor="none", clip_on=False))
    _lax.text(_i + 0.30, 0.5, _n, ha="left", va="center", fontsize=K.F(15))
ax.tick_params(labelsize=K.F(15), length=6, pad=6)
ax.set_ylabel("Power vs baseline (dB)", fontsize=K.FM(16), labelpad=20)
K.bare(ax)
K.panel_letter(cv, fig, 7, 26, "A")
cv.paste(fig)
print("  3A 막대  P " + " ".join("%.4f" % float(st3.loc[b, "P"]) for b in BANDS)
      + " · n " + " ".join("%s=%d" % (c, bar[("Delta", c)][3]) for c, _, _ in CONDS))

# ───────────────── 자료: 행동 15/8 ─────────────────
# Behavioural archive. Repo-relative by default; override with BRAINPT_BEHAV_ZIP.
_BZ = os.environ.get("BRAINPT_BEHAV_ZIP") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "study2", "analysis.zip")
if not os.path.isfile(_BZ):
    raise SystemExit(
        "Behavioural archive not found: %s\n"
        "Participant data are not included in this repository. Set "
        "BRAINPT_BEHAV_ZIP to its path, or request the data from the "
        "corresponding author." % _BZ)
Z = zipfile.ZipFile(_BZ)


def take(n, x=False):
    f = [k for k in Z.namelist() if k.endswith(n) and not k.split("/")[-1].startswith("._")][0]
    return (pd.read_excel if x else pd.read_csv)(io.BytesIO(Z.read(f)))


_K = re.compile(r"^\s*(\d{3})_")


def kn(s):
    m = _K.match(unicodedata.normalize("NFKC", str(s)))
    return int(m.group(1)) % 100 if m else None


def key(df):
    for i in range(df.shape[1]):
        k = df.iloc[:, i].map(kn)
        if k.notna().all():
            return k
    for i in range(df.shape[1]):
        v = pd.to_numeric(df.iloc[:, i], errors="coerce")
        if v.notna().all() and v.nunique() == len(df) and v.between(1, 123).all():
            return v.astype(int) % 100


sf = take("ttest_shortform_change.csv"); sf["num"] = sf.participant_num.astype(int)
G = {}
for n, g in zip(sf.num, sf.group):
    g = str(g).strip()
    G[n] = g if g in ("Experimental", "Control") else ("Experimental" if n in (3, 5) else None)
E15 = sorted(n for n, g in G.items() if g == "Experimental")
CT = sorted(n for n, g in G.items() if g == "Control")
assert len(E15) == 15 and len(CT) == 8, (len(E15), len(CT))
s = sf.set_index("num")
SF = {"pre": (s.total_shortform_minutes_pre * 100.0).to_dict(),
      "post": (s.total_shortform_minutes_post * 100.0).to_dict()}
pre, post = take("BRAIN-PT_preform.xlsx", True), take("BRAIN-PT_postform.xlsx", True)
pre = pre.set_index(key(pre)); post = post.set_index(key(post))


def lead(v):
    m = re.match(r"\s*(\d)", str(v))
    return int(m.group(1)) if m else np.nan


assert pre.iloc[:, 8:26].shape[1] == 18 and post.iloc[:, 7:25].shape[1] == 18
A1 = pre.iloc[:, 8:26].applymap(lead).sum(axis=1) - 18
A2 = post.iloc[:, 7:25].applymap(lead).sum(axis=1) - 18
assert A1.notna().all() and A2.notna().all(), "ASRS 결측"
AS = {"pre": A1.to_dict(), "post": A2.to_dict()}


def behav(region, letter, lpos, D, Lbox, Rbox, ylimL, ytL, ylimR, ytR,
          titles, ylabs, xposL, xposR, label):
    fig = cv.region(*region)
    ax = cv.axes(fig, *Lbox)
    ax.set_xlim(0, 1)
    vals = [D[k][n] for k in ("pre", "post") for n in CT + E15]
    K.fit_ylim(ax, min(vals), max(vals), ylimL, ytL, label + " 좌")
    for ids, col, lc, xs in ((CT, K.INK, GREYLINE, xposL[:2]), (E15, RED, "#F3A6A6", xposL[2:])):
        for n in ids:
            ax.plot(xs, [D["pre"][n], D["post"][n]], "-", color=lc, lw=1.3, zorder=2)
            ax.plot(xs, [D["pre"][n], D["post"][n]], "o", color=col, ms=7, mec="none", zorder=3)
        m = [np.mean([D[k][n] for n in ids]) for k in ("pre", "post")]
        ax.plot(xs, m, "-o", color=col, lw=3.4, ms=15, mfc="white", mec=col, mew=3.0, zorder=5)
    ax.set_xticks(xposL); ax.set_xticklabels(["1", "2"] * 2, fontsize=K.F(15))
    ax.set_xlabel("Visit", fontsize=K.FM(15), labelpad=18)
    ax.tick_params(labelsize=K.F(15), length=5, pad=5)
    ax.set_ylabel(ylabs[0], fontsize=K.FM(16), labelpad=19); K.bare(ax)
    ax.set_title(titles[0], fontsize=K.FM(18.5), pad=13)

    ax2 = cv.axes(fig, *Rbox)
    ax2.set_xlim(0, 1)
    ch = {"C": np.array([D["post"][n] - D["pre"][n] for n in CT], float),
          "E": np.array([D["post"][n] - D["pre"][n] for n in E15], float)}
    K.fit_ylim(ax2, min(v.min() for v in ch.values()), max(v.max() for v in ch.values()),
               ylimR, ytR, label + " 우")
    ax2.axhline(0, color="#8A8A8A", lw=1.6, zorder=1)
    rng = np.random.RandomState(7)
    for (kk, col, fill), xc in zip((("C", K.INK, GREYBOX), ("E", RED, PINK)), xposR):
        v = ch[kk]; q1, md, q3 = np.percentile(v, [25, 50, 75])
        w = 0.278
        lo = v[v >= q1 - 1.5 * (q3 - q1)].min(); hi = v[v <= q3 + 1.5 * (q3 - q1)].max()
        ax2.plot([xc, xc], [lo, q1], color=col, lw=1.6, zorder=3)
        ax2.plot([xc, xc], [q3, hi], color=col, lw=1.6, zorder=3)
        for yy in (lo, hi):
            ax2.plot([xc - w / 4, xc + w / 4], [yy, yy], color=col, lw=1.6, zorder=3)
        ax2.add_patch(Rectangle((xc - w / 2, q1), w, q3 - q1, facecolor=fill,
                                edgecolor=col, lw=1.8, zorder=4))
        ax2.plot([xc - w / 2, xc + w / 2], [md, md], color=col, lw=2.4, zorder=5)
        ax2.plot(xc + rng.uniform(-w * .28, w * .28, len(v)), v, "o", color=col, ms=8,
                 mec="none", zorder=6)
    ax2.tick_params(labelsize=K.F(15), length=5, pad=5)
    ax2.set_xticks(xposR)
    # tick_params 뒤에 와야 15 로 덮이지 않는다 — 제출본 폭(Control 52 px)에 맞춘 크기
    ax2.set_xticklabels(["Control", "Experiment"], fontsize=K.FM(12),
                        rotation=45, ha="right", rotation_mode="anchor")
    ax2.set_ylabel(ylabs[1], fontsize=K.FM(16), labelpad=19); K.bare(ax2)
    ax2.set_title(titles[1], fontsize=K.FM(18.5), pad=13)
    K.panel_letter(cv, fig, lpos[0], lpos[1], letter)
    cv.paste(fig)
    print("  %s  대조 변화 중앙값 %+.1f · 실험 %+.1f" % (label, np.median(ch["C"]), np.median(ch["E"])))


behav((1200, 0, 1990, 576), "B", (1256, 34), SF,
      # JMIR 판에서는 글자를 10 px 로 키우면 "Control"·"Experiment" 가
      # 오른쪽 패널에 안 들어가, 왼쪽을 줄이고 오른쪽을 넓힌다.
      (1352, 1555, 82, 480), (1700, 1968, 82, 480),
      (-50, 350), [-50, 0, 50, 100, 150, 200, 250, 300, 350],
      (-300, 200), [-300, -200, -100, 0, 100, 200],
      ("Short-form use", "Change"), ("Minutes per day", "Change (min/day)"),
      [0.1622, 0.3807, 0.6367, 0.8552], [0.2562, 0.7809], "3B")
behav((1200, 576, 1990, 1150), "C", (1262, 614), AS,
      (1352, 1555, 660, 1040), (1700, 1968, 660, 1040),
      (0, 60), [0, 10, 20, 30, 40, 50, 60],
      (-30, 20), [-30, -20, -10, 0, 10, 20],
      ("ASRS total score", "Change"), ("Score", "Change (points)"),
      [0.1595, 0.3807, 0.6340, 0.8552], [0.2562, 0.7809], "3C")

_ck = cv.dump_checks("Figure_3")
p = cv.save("Figure_3_R3%s.png" % SUFFIX)
if SUFFIX:
    K.compare("Figure_3", p, K.OUT + "/compare_Figure_3_JMIR.png",
              ref_path=K.OUT + "/Figure_3_R3.png")
else:
    K.compare("Figure_3", p, K.OUT + "/compare_Figure_3.png")

