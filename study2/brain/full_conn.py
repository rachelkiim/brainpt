"""All 91 channel-pair wPLI, under a chosen bad-channel rule.

The deterministic counterpart of `published/full_conn.py`. Two differences and
no others:

  * the rule is an argument and defaults to R3, where the published version
    always used the published rule;
  * band membership comes from `band_mask`, so the 8 and 12 Hz bins fall in one
    band rather than two.

The 91 pairs include the four pre-specified frontoparietal pairs, so both the
theory-based result and the whole-montage sweep come from a single pass.
"""
import os
import sys
from itertools import combinations

import numpy as np

# 전처리·wPLI 모듈은 common/eeg 에 있다 (저장소 뿌리 기준)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "common", "eeg"))
from wpli_analysis import wpli, psi, load_marker
from eeg_pipeline import (run_preprocessing, run_preprocessing_from_raw,
                          EEG_CHANNELS, DEFAULT_RULE)

# Delta is excluded from connectivity: one cycle at 1 Hz is a whole second and
# the shortest analysed block is 15 s, which holds too few cycles for a stable
# phase-lag estimate. `03_exclusions.md` states this.
BANDS = {'Theta': (4, 8), 'Alpha': (8, 12), 'Beta': (12, 30)}
PAIRS = list(combinations(range(14), 2))        # 91
# Stored as index pairs, not name strings. `combinations` emits each pair in
# channel order, so F4-P8 comes out as "P8-F4" and AF4-P8 as "P8-AF4": matching
# on the written name silently misses two of the four. That is the same reversal
# that made `Figure_C5.xlsx` look as though it contradicted the manuscript.
THEORY = [('F3', 'P7'), ('F4', 'P8'), ('AF3', 'P7'), ('AF4', 'P8')]
THEORY_IDX = {tuple(sorted((EEG_CHANNELS.index(a), EEG_CHANNELS.index(b))))
              for a, b in THEORY}
MIN_BLOCK_SEC = 15


def _events(cleaned, orig_n, marker_rows, trim_s, trim_e):
    fs = cleaned.info['sfreq']
    scale = cleaned.n_times / orig_n
    ev = {}
    for lat, dur, typ in marker_rows:
        s = max(0, round(lat * scale))
        e = min(cleaned.n_times, round((lat + dur) * scale))
        ev[typ] = (s, e)
    if 'baseline' in ev:
        s, e = ev['baseline']
        ev['baseline'] = (s + int(trim_s * fs), e - int(trim_e * fs))
    return ev, fs


def process_full(source, marker_path, from_csv=False, trim_s=30, trim_e=20,
                 rule=DEFAULT_RULE, with_psi=False):
    """{(condition, pair, band): wPLI} for all 91 pairs.

    `from_csv` reads an EmotivPRO export instead of an EDF, which one Study 2
    recording needs. The loader only reads data; the rule is applied here, by
    the deterministic pipeline, so the published rule is not reintroduced.
    """
    if from_csv:
        from csv_loader import load_emotivpro_csv_as_raw   # common/eeg
        cleaned, orig_n = run_preprocessing_from_raw(
            load_emotivpro_csv_as_raw(source), rule=rule)
    else:
        cleaned, orig_n = run_preprocessing(source, rule=rule)

    ev, fs = _events(cleaned, orig_n, load_marker(marker_path), trim_s, trim_e)
    data = cleaned.get_data()

    out = {}
    for cond, (s, e) in ev.items():
        if (e - s) / fs < MIN_BLOCK_SEC:
            continue
        seg = data[:, s:e]
        for (ia, ib) in PAIRS:
            nm = "%s-%s" % (EEG_CHANNELS[ia], EEG_CHANNELS[ib])
            for bn, br in BANDS.items():
                out[(cond, nm, bn)] = wpli(seg[ia], seg[ib], fs, br)
                if with_psi and (ia, ib) in THEORY_IDX:
                    out[(cond, "PSI_" + nm, bn)] = psi(seg[ia], seg[ib], fs, br)
    return out
