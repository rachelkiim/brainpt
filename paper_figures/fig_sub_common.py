# -*- coding: utf-8 -*-
"""제출본 그림 위에 바뀐 패널만 덮어 그리기 위한 공용 도구.

제출본 PNG 를 바탕으로 두고, 지정한 사각형 영역만 새로 그려 붙인다.
건드리지 않은 영역은 픽셀까지 그대로 남으므로 "바뀐 곳이 숫자뿐"임을
비교 이미지로 바로 확인할 수 있다.
"""
import io
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

DPI = 100
REF = "figures_R3/reference"
OUT = "figures_R3/submitted_style"

# JMIR 규정(긴 변 1200 px)에 맞출 때 쓰는 축척과 글자 바닥값.
# 좌표는 제출본 픽셀 그대로 쓰고 dpi 만 낮춰 줄이므로, 배치는 비율이 유지된다.
# 글자는 함께 줄면 읽히지 않으므로 MINPT 아래로는 내려가지 않게 한다.
NAVY = "#435272"        # Short-form / Visit 1
GREEN = "#53897B"       # BrainPT / Visit 2
TERRA = "#B65E46"       # Task
SALMON = "#D6A490"      # Short-form 2
INK = "#1A1A1A"
GREY_BOX = "#D3D3D3"
STRIP = "#E5E5E5"

SCALE = 1.0          # 그리는 해상도 (1.0 = 제출본 픽셀 그대로)
LS = 1.0             # 배치 기준 축척 (1200 px 판) — 글자 바닥값은 늘 이것으로 정한다
YS = 1.0             # 세로 늘림 — 1200 px 판에서 세로를 1200 까지 쓰기 위한 것
CAP = 0.662          # Times 대문자/숫자 높이 / 글자 크기
MIN_SMALL = MIN_MED = MIN_PANEL = 0.0
SUBMITTED = {"Figure_2": (2320, 1520), "Figure_3": (1990, 1150), "Figure_4": (1672, 1240)}
# JMIR 웹 화면은 그림을 약 0.6 배로 줄여 보여 준다 → 1200 px 판에서 아래 높이를 보장한다
PX_SMALL, PX_MED, PX_PANEL = 14.0, 16.0, 22.0


PANEL_LETTERS = []    # 그린 패널 문자 (게이트에서 개수를 확인한다)
TEXT_OVERLAP = []     # (영역 x0, y0, 두 번 칠해진 화소 수) — 글자끼리 겹쳤는지
TEXT_PAIRS = []       # (글자1, 글자2, 겹친 화소 수)
HYPHENS = []          # 마이너스 자리에 하이픈(-)을 쓴 글자
EXTRA = {}            # 그림마다 게이트에 넘길 기록

# 낱말 하이픈(Short-form)은 두고, 숫자 앞 마이너스 자리의 하이픈만 잡는다
import re as _re
_HYPHEN = _re.compile(r"(?<![A-Za-z])-(?=[\d.])")


def panel_letter(cv, fig, x, y, ch, stretched=False):
    """패널 문자를 같은 크기·같은 규칙으로 그리고 기록한다."""
    fx, fy = cv.fx(fig, x, y, stretched=stretched)
    fig.text(fx, fy, ch, fontsize=FP(24), fontweight="bold", ha="left", va="center")
    PANEL_LETTERS.append(ch)


def set_layout(name, render_scale=None, use_full_height=True):
    """배치(세로 늘림·글자 바닥값)는 1200 px 판 기준으로 한 번만 정하고,
    그리는 해상도만 render_scale 로 바꾼다. 그래야 전체 크기판이 같은 배치가 된다."""
    global SCALE, LS, YS, MIN_SMALL, MIN_MED, MIN_PANEL
    W, H = SUBMITTED[name]
    LS = 1200.0 / W
    YS = (1200.0 / (H * LS)) if use_full_height else 1.0
    SCALE = LS if render_scale is None else float(render_scale)
    f = lambda px: px / (CAP * LS * DPI / 72.0)
    MIN_SMALL, MIN_MED, MIN_PANEL = f(PX_SMALL), f(PX_MED), f(PX_PANEL)
    del PANEL_LETTERS[:]; del TEXT_OVERLAP[:]; del TEXT_PAIRS[:]; del HYPHENS[:]
    EXTRA.clear()
    return dict(scale=SCALE, layout_scale=LS, ystretch=YS,
                small=MIN_SMALL, med=MIN_MED, panel=MIN_PANEL)


def Y(y):
    """제출본 y → 세로를 늘린 배치의 y."""
    return y * YS


def F(size):
    """눈금 숫자·개수 표기·t 라벨·컬러바 숫자·범례 — 가장 작은 글자."""
    return max(float(size), MIN_SMALL)


def FM(size):
    """축 제목·조건/대역 이름·P 라벨."""
    return max(float(size), MIN_MED)


def FP(size):
    """패널 문자 A·B·C·D."""
    return max(float(size), MIN_PANEL)


def ink_px(size, which="small", ratio=CAP):
    """1200 px 판에서 그 글자의 실제 픽셀 높이."""
    fs = {"small": F, "med": FM, "panel": FP}[which](size)
    return ratio * fs * (DPI * LS) / 72.0


def apply_font():
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "axes.unicode_minus": True,
        "axes.linewidth": 1.6,
        "xtick.major.width": 1.6,
        "ytick.major.width": 1.6,
        "text.color": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "savefig.facecolor": "white",
    })


class Canvas(object):
    """제출본 좌표계로 그리되, 세로를 YS 배 늘린 흰 바탕 위에 올린다.

    제출본 래스터에서 그대로 가져올 것(2B 뇌 지도 등)만 paste_raster 로 붙인다.
    나머지는 전부 코드로 그리므로 세로를 늘려도 일그러지지 않는다.
    """

    def __init__(self, name):
        self.name = name
        self.ref = Image.open(os.path.join(REF, "submitted_%s.png" % name)).convert("RGB")
        self.W, self.H = self.ref.size
        self.s = SCALE
        self.OW = int(round(self.W * self.s))
        self.OH = int(round(Y(self.H) * self.s))
        self.base = Image.new("RGB", (self.OW, self.OH), "white")
        self.painted = []

    def _sc(self, v):
        return int(round(v * self.s))

    def paste_raster(self, x0, y0, x1, y1, dx=0, dy=0, sc=1.0, at=None):
        """제출본의 (x0,y0)-(x1,y1) 을 비율 그대로 가져와 늘어난 자리 가운데에 붙인다.

        dx 만큼 가로로 옮길 수 있다(컬러바 글자 자리를 내주려고 쓴다).
        돌려주는 값은 실제로 놓인 자리 (x, y_top, y_bottom) — 늘린 좌표계.
        """
        src = self.ref.crop((x0, y0, x1, y1))
        w2, h2 = (x1 - x0) * sc, (y1 - y0) * sc
        dst_x = (x0 + dx) if at is None else at
        tw = self._sc(dst_x + w2) - self._sc(dst_x)
        slot0, slot1 = Y(y0), Y(y1)
        ytop = slot0 + (slot1 - slot0 - h2) / 2.0 + dy
        th = self._sc(ytop + h2) - self._sc(ytop)
        if src.size != (tw, th):
            src = src.resize((max(tw, 1), max(th, 1)), Image.LANCZOS)
        self.base.paste(src, (self._sc(dst_x), self._sc(ytop)))
        self.painted.append(("raster", dst_x, ytop, dst_x + w2, ytop + h2))
        return dst_x, ytop, ytop + h2

    def sample_colormap(self, x0, y0, x1, y1):
        """제출본 컬러바에서 색을 그대로 뽑아 colormap 을 만든다 (직접 다시 그리려고)."""
        import matplotlib.colors as mcolors
        a = np.asarray(self.ref.crop((x0, y0, x1, y1)).convert("RGB"), float) / 255.0
        cols = a.mean(axis=1)[::-1]          # 위가 최댓값이므로 뒤집는다
        return mcolors.ListedColormap(cols)

    def region_abs(self, x0, ya, x1, yb):
        """y 를 이미 늘린 좌표로 주는 region (래스터에 맞춰 글자를 얹을 때)."""
        w, h = x1 - x0, yb - ya
        fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI)
        fig.patch.set_facecolor("white")
        fig._bp_origin = (x0, ya, w, h)
        return fig

    def region(self, x0, y0, x1, y1):
        w, h = x1 - x0, Y(y1) - Y(y0)
        fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI)
        fig.patch.set_facecolor("white")
        fig._bp_origin = (x0, Y(y0), w, h)
        return fig

    @staticmethod
    def axes(fig, L, R, T, B, keep_aspect=False):
        """제출본 축 상자를 쓰되 y 는 늘어난 좌표로 옮긴다.

        keep_aspect=True 면 원래 가로세로비를 지켜 가운데에 놓는다
        (지형도 머리·행렬처럼 늘이면 일그러지는 것).
        """
        x0, y0, w, h = fig._bp_origin
        t, b = Y(T), Y(B)
        if keep_aspect:
            want = float(B - T)          # 원래 높이를 지킨다
            if b - t > want:
                mid = (t + b) / 2.0
                t, b = mid - want / 2.0, mid + want / 2.0
        return fig.add_axes([(L - x0) / w, 1.0 - (b - y0) / h,
                             (R - L) / w, (b - t) / h])

    @staticmethod
    def axes_abs(fig, L, R, ta, ba):
        """y 를 이미 늘린 좌표로 주는 axes."""
        x0, y0, w, h = fig._bp_origin
        return fig.add_axes([(L - x0) / w, 1.0 - (ba - y0) / h,
                             (R - L) / w, (ba - ta) / h])

    @staticmethod
    def fx(fig, x, y, stretched=False):
        """절대 픽셀 → figure 분율. y 는 제출본 좌표(자동으로 늘림 적용)."""
        x0, y0, w, h = fig._bp_origin
        yy = y if stretched else Y(y)
        return (x - x0) / w, 1.0 - (yy - y0) / h

    def _check_text(self, fig):
        """글자 하나씩만 그려 보고 두 번 칠해지는 화소가 있는지 센다.

        돌린 글자는 네모 상자로 재면 서로 겹친 것처럼 보이므로, 실제로 찍힌
        잉크를 세는 방식으로 확인한다.
        """
        import matplotlib.text as mtext
        from matplotlib.axis import Axis, Tick
        from matplotlib.axes import Axes
        from matplotlib.figure import Figure
        # 눈금 아티스트는 처음 그릴 때 새로 만들어진다. 먼저 한 번 그려서
        # 모두 존재하게 한 뒤에 모아야 숨김이 빠짐없이 먹는다.
        fig.canvas.draw()
        # 축 제목의 자리는 "눈금 글자가 차지한 폭"에서 계산된다. 검사하느라
        # 다른 글자를 숨기면 제목이 눈금 쪽으로 당겨져 없던 겹침이 생기므로,
        # 지금 자리를 그대로 못박아 둔다.
        saved = []
        for _ax in fig.axes:
            inv = _ax.transAxes.inverted()
            for _axis in (_ax.xaxis, _ax.yaxis):
                _p = _axis.label.get_position()
                saved.append((_axis, _axis._autolabelpos, _p,
                              _axis.label.get_transform()))
                if _axis is _ax.yaxis:      # (화면 px, 축 비율)
                    _axis.set_label_coords(inv.transform((_p[0], 0))[0], _p[1])
                else:                       # (축 비율, 화면 px)
                    _axis.set_label_coords(_p[0], inv.transform((0, _p[1]))[1])
        KEEP = (Figure, Axes, Axis, Tick, mtext.Text)
        texts = [a for a in fig.findobj(mtext.Text)
                 if a.get_visible() and a.get_text().strip()]
        if len(texts) < 2:
            return 0
        hidden = [a for a in fig.findobj()
                  if not isinstance(a, KEEP) and a.get_visible()]
        for a in hidden:
            a.set_visible(False)
        for a in texts:
            a.set_visible(False)
        acc = owner = None
        pairs = {}
        for i, a in enumerate(texts):
            a.set_visible(True)
            b = io.BytesIO()
            fig.savefig(b, format="png", dpi=DPI * self.s, facecolor="white")
            a.set_visible(False)
            b.seek(0)
            m = (np.asarray(Image.open(b).convert("L")) < 170)
            if acc is None:
                acc = m.astype(np.uint8)
                owner = np.where(m, i, -1).astype(np.int16)
            else:
                hit = m & (owner >= 0)
                if hit.any():
                    for j in np.unique(owner[hit]):
                        k = (texts[int(j)].get_text(), a.get_text())
                        pairs[k] = pairs.get(k, 0) + int((hit & (owner == j)).sum())
                acc += m
                owner = np.where(m & (owner < 0), i, owner)
        for a in hidden:
            a.set_visible(True)
        for a in texts:
            a.set_visible(True)
        for _axis, _auto, _pos, _tr in saved:   # 검사 전 상태로 되돌린다
            _axis.label.set_transform(_tr)
            _axis.label.set_position(_pos)
            _axis._autolabelpos = _auto
        TEXT_PAIRS.extend((u, v, n) for (u, v), n in sorted(
            pairs.items(), key=lambda kv: -kv[1]))
        return int((acc >= 2).sum())

    def paste(self, fig, check_text=True):
        x0, y0, w, h = fig._bp_origin
        if check_text:
            import matplotlib.text as _mt
            for _a in fig.findobj(_mt.Text):      # 마이너스 자리의 하이픈 찾기
                _s = _a.get_text()
                if _a.get_visible() and _HYPHEN.search(_s):
                    HYPHENS.append(_s)
            TEXT_OVERLAP.append((int(x0), int(y0), self._check_text(fig)))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=DPI * self.s, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
        sx0, sy0 = self._sc(x0), self._sc(y0)
        tw, th = self._sc(x0 + w) - sx0, self._sc(y0 + h) - sy0
        if im.size != (tw, th):
            im = im.resize((tw, th), Image.LANCZOS)
        self.base.paste(im, (sx0, sy0))
        self.painted.append(("draw", x0, y0, w, h))

    def dump_checks(self, name):
        import json
        d = {"panel_letters": list(PANEL_LETTERS),
             "hyphens": list(HYPHENS),
             "extra": dict(EXTRA),
             "text_overlap_px": int(sum(n for _, _, n in TEXT_OVERLAP)),
             "text_overlap_by_region": [list(r) for r in TEXT_OVERLAP],
             "text_overlap_pairs": [list(r) for r in TEXT_PAIRS]}
        with io.open(os.path.join("figures_R3", "_checks_%s.json" % name),
                     "w", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False, indent=1))
        return d

    def save(self, name):
        os.makedirs(OUT, exist_ok=True)
        p = os.path.join(OUT, name)
        self.base.save(p, compress_level=1)
        print("  %-26s %s  %.2f MB  (세로 늘림 %.3f배, 그린 영역 %d곳)"
              % (name, self.base.size, os.path.getsize(p) / 1048576.0, YS,
                 len(self.painted)))
        return p


def bare(ax, left=True, bottom=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)


def compare(name, new_path, out_path, crops=None, ref_path=None):
    """기준 그림과 새 그림을 위아래로 붙인 비교 이미지."""
    a = Image.open(ref_path or os.path.join(REF, "submitted_%s.png" % name)).convert("RGB")
    b = Image.open(new_path).convert("RGB")
    if a.size != b.size:          # 크기가 다르면 각자 원래 크기로 위아래에 놓는다
        W = max(a.size[0], b.size[0]); pad = 14
        out = Image.new("RGB", (W, a.size[1] + b.size[1] + pad * 3), "#BBBBBB")
        out.paste(a, (0, pad)); out.paste(b, (0, a.size[1] + pad * 2))
        out.save(out_path)
        print("    비교 이미지 %s  (위 %s / 아래 %s)"
              % (os.path.basename(out_path), a.size, b.size))
        return None
    W, H = a.size
    pad = 14
    out = Image.new("RGB", (W, H * 2 + pad * 3), "#BBBBBB")
    out.paste(a, (0, pad)); out.paste(b, (0, H + pad * 2))
    out.save(out_path)
    d = np.abs(np.array(a).astype(int) - np.array(b).astype(int)).sum(axis=2)
    ch = (d > 18)
    print("    다른 픽셀 %.2f%%  (비교 이미지 %s)"
          % (100.0 * ch.mean(), os.path.basename(out_path)))
    return ch


def fit_ylim(ax, lo, hi, ref, ticks, label, pad=0.06):
    """제출본 y 범위를 쓰되, R3 값이 밖으로 나가면 넓히고 알린다.

    값이 축 밖으로 잘려 보이지 않는 일이 없도록 하는 게이트.
    """
    r0, r1 = ref
    if lo >= r0 and hi <= r1:
        ax.set_ylim(r0, r1); ax.set_yticks(ticks)
        return ref, ticks, False
    span = hi - lo
    n0 = min(r0, lo - span * pad); n1 = max(r1, hi + span * pad)
    step = abs(ticks[1] - ticks[0]) if len(ticks) > 1 else 1.0
    import numpy as _np
    nt = _np.arange(_np.ceil(n0 / step) * step, n1 + step * .01, step)
    nt = [float(t) for t in nt if n0 <= t <= n1]
    ax.set_ylim(n0, n1); ax.set_yticks(nt)
    print("    ! %s: 자료 %.2f~%.2f 가 제출본 범위 %.2f~%.2f 를 벗어나 "
          "%.2f~%.2f 로 넓혔습니다" % (label, lo, hi, r0, r1, n0, n1))
    return (n0, n1), nt, True
