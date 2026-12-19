# -*- coding: utf-8 -*-
"""Figure 2 의 B(아래 막대·t 라벨·컬러바 글자)와 C(개인 값 겹친 막대).

2B 막대 높이는 제출본 픽셀에서 읽은 값을 그대로 쓴다(좌·중·우 묶음 정의가
없어 다시 계산할 수 없다). ch01(R-DLPFC)만 워크북의 정확한 값을 쓴다.
2C 는 JMIR 의 "단순 막대그래프 금지"에 맞춰 참가자별 점(n=9)을 겹친다.
"""
import json
import numpy as np
import pandas as pd
import fig_sub_common as K

CONDS = ["Short-form 1", "BrainPT", "Short-form 2", "Task"]
CKEY = ["shortform1", "brainpt", "shortform2", "task"]
CCOL = [K.NAVY, K.GREEN, K.SALMON, K.TERRA]
PX = json.load(open("figures_R3/_F2B_pixels.json"))
# 제출본은 조건마다 x축 바닥선이 끊겨 있다 (픽셀에서 읽음)
SPINES = [(906, 1201), (1233, 1529), (1560, 1856), (1887, 2183)]
# 1200 px 판에서 글자를 키우려면 오른쪽에 컬러바 자리가 필요하다.
# 2B 전체(지도·막대·라벨)를 0.88 배로 줄이고 오른쪽으로 옮긴다.
MAP_CROP = (900, 142, 2205, 310)
MAP_SC, MAP_X0 = 0.88, 960.0


def TX(x):
    """제출본 2B 좌표 → 줄여서 옮긴 좌표."""
    return MAP_X0 + (x - MAP_CROP[0]) * MAP_SC


def ch01():
    """ch01 참가자별 beta (n=9) 와 조건별 평균·SEM·t."""
    d = pd.read_excel("_tmp_figs/Figure_A3.xlsx", "02_analysis")
    assert len(d) == 9, len(d)
    assert d["initials"].astype(str).str.fullmatch(r"S[12]-\d\d").all(), "비식별 코드가 아니다"
    V = {k: d[k].values.astype(float) for k in CKEY}
    m = {k: V[k].mean() for k in CKEY}
    se = {k: V[k].std(ddof=1) / np.sqrt(9) for k in CKEY}
    t = {k: m[k] / se[k] for k in CKEY}
    return V, m, se, t


def panel_B(cv, fig, V, m, se, t, dx=0):
    """아래 막대 + t 라벨. 지도 4장은 제출본 래스터 그대로 둔다."""
    L, R, T, B, Z, PPU = TX(906), TX(2183), 377, 699, 557, 536.0
    ax = cv.axes(fig, L, R, T, B)
    ax.set_xlim(L, R); ax.set_ylim((Z - B) / PPU, (Z - T) / PPU)
    ax.axhline(0, color="#8A8A8A", lw=1.4, ls=(0, (4, 4)), zorder=1)
    xt, xl = [], []
    for gi, cond in enumerate(CONDS):
        rows = PX["groups"][cond]
        for k, r in enumerate(rows):
            v, s = r["value"], r["sem"]
            if k == 0:                       # R-DLPFC = ch01 → 워크북의 정확한 값
                v, s = m[CKEY[gi]], se[CKEY[gi]]
            col = K.INK if k == 0 else CCOL[gi]
            ax.bar(TX(r["xc"]), v, width=47 * MAP_SC, color=col, zorder=2)
            ax.errorbar(TX(r["xc"]), v, yerr=s, color=K.INK, lw=1.9, capsize=6,
                        capthick=1.9, fmt="none", zorder=3)
            xt.append(TX(r["xc"])); xl.append(r["label"])
    ROT = 90 if K.SCALE != 1.0 else 0
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=K.FM(13.5), rotation=ROT,
                       ha="center", va="top")
    ax.set_yticks([0.3, 0.2, 0.1, 0.0, -0.1, -0.2])
    ax.tick_params(labelsize=K.F(17.5), length=6, pad=4 if ROT else 5)
    ax.set_ylabel("HbO $\\beta$", fontsize=K.FM(19), labelpad=20)
    K.bare(ax, bottom=False)
    for sx0, sx1 in SPINES:          # 제출본은 조건마다 바닥선이 끊겨 있다
        ax.plot([TX(sx0), TX(sx1)], [(Z - B) / PPU] * 2, color=K.INK, lw=1.6,
                clip_on=False, zorder=4)
    ax.text(TX(PX["groups"]["Task"][0]["xc"]), 0.284, "$P$=.002",
            ha="center", va="bottom", fontsize=K.FM(14))
    for xc, k in zip((1065, 1388, 1713, 2036), CKEY):   # 지도 아래 t 라벨
        fx, fy = cv.fx(fig, TX(xc), 328)
        bold = (k == "task")
        # %+ 는 하이픈을 쓴다 → 다른 곳과 같이 마이너스 기호(U+2212)로 바꾼다
        fig.text(fx, fy, ("ch01 $t$=%+.2f" % t[k]).replace("-", "−"),
                 ha="center", va="center",
                 fontsize=K.F(12), fontweight="bold" if bold else "normal")
    return {c: [(r["label"], (m[CKEY[i]] if j == 0 else r["value"]))
                for j, r in enumerate(PX["groups"][c])]
            for i, c in enumerate(CONDS)}


def panel_B_titles(cv, fig, dx=0):
    """지도 위 조건 제목 — 제출본 래스터는 1200 px 에서 7.8 px 라 다시 그린다."""
    for xc, lab in zip((1064, 1388, 1713, 2036), CONDS):
        fx, fy = cv.fx(fig, TX(xc), 123)
        fig.text(fx, fy, lab, ha="center", va="center", fontsize=K.FM(12.8))


def panel_B_cbar(cv, fig, ytop, ybot):
    """컬러바를 제출본 색 그대로 다시 그린다.

    제출본 래스터를 그대로 쓰면 1200 px 에서 숫자가 7.8 px 이고, 글자를 키우면
    오른쪽 끝에서 잘린다. 그래서 색만 제출본에서 뽑아 넓은 자리에 다시 그린다.
    """
    cmap = cv.sample_colormap(2226, 175, 2237, 280)
    cax = cv.axes_abs(fig, 2140, 2170, ytop + 18, ybot - 18)
    cax.imshow(np.linspace(0, 1, 256).reshape(-1, 1), aspect="auto", cmap=cmap,
               origin="lower", extent=[0, 1, -3.6, 3.6])
    cax.set_xticks([]); cax.set_ylim(-3.6, 3.6)
    cax.set_yticks([-3.6, 0, 3.6])
    cax.set_yticklabels(["−3.6", "0", "+3.6"], fontsize=K.F(7.1))
    cax.yaxis.tick_right(); cax.tick_params(length=4, pad=4)
    for s in cax.spines.values():
        s.set_linewidth(1.2)
    fx, fy = cv.fx(fig, 2280, (ytop + ybot) / 2.0, stretched=True)
    fig.text(fx, fy, "Student's $t$", ha="center", va="center",
             fontsize=K.FM(10.7), rotation=270)


def panel_C(cv, fig, V, m, se):
    """ch01 막대 + 참가자별 점 (JMIR: 단순 막대그래프 금지)."""
    L, R, T, B, Z, PPU = 185, 600, 934, 1330, 1231, 874.0
    XC = [237, 341, 445, 549]
    ax = cv.axes(fig, L, R, T, B)
    ax.set_xlim(L, R)
    ref = (-0.2002, 0.3398)      # 제출본 2C 의 y 범위
    lo = min(float(V[k].min()) for k in CKEY)
    hi = max(float(V[k].max()) for k in CKEY)
    lo = min(lo, min(m[k] - se[k] for k in CKEY))
    hi = max(hi, max(m[k] + se[k] for k in CKEY))
    # dz 라벨은 라벨 폭(≈190 px)이 막대 간격(104 px)보다 넓어 가로로는 반드시
    # 겹친다. 그래서 둘을 위아래로 한 줄씩 벌리고, 모든 개인 점보다 위에 둔다.
    sp = ref[1] - ref[0]
    gtop = max(max(float(V[k].max()), m[k] + se[k]) for k in CKEY)
    hi = max(hi, gtop + sp * 0.62)
    (y0, y1), _, widened = K.fit_ylim(ax, lo, hi, ref, [0.3, 0.2, 0.1, 0.0, -0.1, -0.2],
                                      "2C (개인 값 n=9)")
    out = sum(int((V[k] < ref[0]).sum() + (V[k] > ref[1]).sum()) for k in CKEY)
    ax.axhline(0, color="#8A8A8A", lw=1.4, ls=(0, (4, 4)), zorder=1)
    rng = np.random.RandomState(11)
    for i, k in enumerate(CKEY):
        ax.bar(XC[i], m[k], width=70, color=CCOL[i], zorder=2)
        ax.errorbar(XC[i], m[k], yerr=se[k], color=K.INK, lw=2.0, capsize=7,
                    capthick=2.0, fmt="none", zorder=3)
        ax.plot(XC[i] + rng.uniform(-16, 16, 9), V[k], "o", ms=7.5, mfc="none",
                mec=K.INK, mew=1.5, zorder=5)          # 2A 와 같은 빈 원
    ax.set_xticks(XC)
    ax.set_xticklabels(["Short-form 1", "BrainPT", "Short-form 2", "Task"],
                       fontsize=K.FM(19), rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(labelsize=K.F(19), length=6, pad=5)
    ax.set_ylabel("ch01 HbO $\\beta$ (a.u.)", fontsize=K.FM(21), labelpad=20)
    K.bare(ax)
    # 자리는 축 비율로 잡는다 — 축 범위가 넓어져도 줄 간격이 유지된다
    gfrac = (gtop - y0) / (y1 - y0)
    for i, (k, lab) in enumerate((("task", "$d_z$=1.47**"), ("shortform2", "$d_z$=1.02*"))):
        ax.text(XC[CKEY.index(k)], gfrac + 0.035 + 0.155 * i, lab,
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=K.FM(19))
    print("    2C 개인 값 %d개가 제출본 범위 %.3f~%.3f 밖 → 축을 %.3f~%.3f 로 넓힘"
          % (out, ref[0], ref[1], y0, y1))
    return out, (y0, y1), ref
