"""Frontoparietal wPLI connectivity, pre-specified channel pairs (Buschman & Miller 2007)."""
import numpy as np, mne, os, re, pickle, sys
import csv, io
import openpyxl
mne.set_log_level('ERROR')
# Sibling modules live next to this file. The original analysis inserted an
# absolute path from the machine it ran on, so imports resolved from the
# working directory and the code only ran when launched from its own folder.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eeg_pipeline import (run_preprocessing, EEG_CHANNELS,
                          canonical_condition, band_mask)

PAIRS = [('F3','P7'), ('F4','P8'), ('AF3','P7'), ('AF4','P8')]
BANDS = {'Theta':(4,8), 'Alpha':(8,12), 'Beta':(12,30)}

def wpli(x, y, fs, band, epoch_sec=2.0, overlap=0.5):
    """
    weighted Phase Lag Index (Vinck et al. 2011, NeuroImage)
    wPLI = |E{Im(Sxy)}| / E{|Im(Sxy)|}, with the expectation taken over the epoch axis.
    Continuous data are split into epochs, the cross-spectrum is computed per epoch, and
    the epochs are then averaged.
    """
    n = int(fs*epoch_sec)
    step = int(n*(1-overlap))
    if len(x) < n*3:   # at least 3 epochs
        return np.nan
    win = np.hanning(n)
    starts = range(0, len(x)-n+1, step)
    Sxy = []
    for s0 in starts:
        xs = (x[s0:s0+n] - x[s0:s0+n].mean()) * win
        ys = (y[s0:s0+n] - y[s0:s0+n].mean()) * win
        X = np.fft.rfft(xs); Y = np.fft.rfft(ys)
        Sxy.append(X * np.conj(Y))
    Sxy = np.array(Sxy)                      # (n_epoch, n_freq)
    if Sxy.shape[0] < 3: return np.nan
    freqs = np.fft.rfftfreq(n, 1/fs)
    # Same half-open convention as the band-power path; see `band_mask`
    # in eeg_pipeline. Without this the 8 and 12 Hz bins would enter two
    # bands here while entering one in the power analysis.
    idx = band_mask(freqs, band)
    if not idx.any(): return np.nan
    im = np.imag(Sxy[:, idx])                # (n_epoch, n_band_freq)
    num = np.abs(im.mean(axis=0))            # mean over epochs -> per frequency
    den = np.abs(im).mean(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.where(den>0, num/den, np.nan)
    return float(np.nanmean(w))              # mean over frequencies within the band


def load_marker(path):
    # 2026-12-14: 방문 1 의 S1-03 마커만 .csv 로 보관돼 있다. 이전 판은 xlsx 만
    # 읽었고, 호출부(markers_for)가 .csv 를 조용히 건너뛰어 해당 참가자가 모든
    # acute V1 산출물에서 경고 없이 빠져 있었다. 두 형식을 같은 자리에서 받는다.
    if path.lower().endswith(".csv"):
        with io.open(path, encoding="utf-8-sig", newline="") as fh:
            rows = [tuple(r) for r in csv.reader(fh)]
    else:
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        ws = wb[wb.sheetnames[0]]
        rows = list(ws.iter_rows(values_only=True))
    # Condition names are canonicalised here so every caller of load_marker
    # sees the same labels; see CONDITION_RENAME in eeg_pipeline.
    return [(float(r[0]), float(r[1]), canonical_condition(str(r[2]).strip()))
            for r in rows[1:]
            if r[0] is not None and str(r[0]).strip() != ""
            and r[2] is not None and str(r[2]).strip() != ""]

def process(edf, marker_path, trim_s=30, trim_e=20):
    rows = load_marker(marker_path)
    cleaned, orig_n = run_preprocessing(edf)
    fs = cleaned.info['sfreq']; scale = cleaned.n_times/orig_n
    ev = {}
    for lat,dur,typ in rows:
        s=max(0,round(lat*scale)); e=min(cleaned.n_times, round((lat+dur)*scale))
        ev[typ]=(s,e)
    if 'baseline' in ev:
        s,e = ev['baseline']; ev['baseline']=(s+int(trim_s*fs), e-int(trim_e*fs))
    data = cleaned.get_data()
    out = {}
    for cond,(s,e) in ev.items():
        if (e-s)/fs < 15: continue
        seg = data[:, s:e]
        for (a,b) in PAIRS:
            ia, ib = EEG_CHANNELS.index(a), EEG_CHANNELS.index(b)
            for bn, br in BANDS.items():
                out[(cond, f"{a}-{b}", bn)] = wpli(seg[ia], seg[ib], fs, br)
                out[(cond, f"PSI_{a}-{b}", bn)] = psi(seg[ia], seg[ib], fs, br)
    return out


def psi(x, y, fs, band, epoch_sec=2.0, overlap=0.5):
    """
    Phase Slope Index (Nolte et al. 2008, PRL)
    Positive means x leads y, negative means y leads x.
    A directional measure robust to volume conduction (instantaneous mixing).
    """
    n = int(fs*epoch_sec); step = int(n*(1-overlap))
    if len(x) < n*3: return np.nan
    win = np.hanning(n)
    Sxy=[]; Sxx=[]; Syy=[]
    for s0 in range(0, len(x)-n+1, step):
        xs=(x[s0:s0+n]-x[s0:s0+n].mean())*win
        ys=(y[s0:s0+n]-y[s0:s0+n].mean())*win
        X=np.fft.rfft(xs); Y=np.fft.rfft(ys)
        Sxy.append(X*np.conj(Y)); Sxx.append(np.abs(X)**2); Syy.append(np.abs(Y)**2)
    Sxy=np.array(Sxy).mean(axis=0); Sxx=np.array(Sxx).mean(axis=0); Syy=np.array(Syy).mean(axis=0)
    C = Sxy/np.sqrt(Sxx*Syy)          # complex coherency
    freqs=np.fft.rfftfreq(n,1/fs)
    # Same half-open convention as band_mask; psi was missed when wpli was
    # corrected, which would have left the two using different band edges.
    idx=np.where(band_mask(freqs, band))[0]
    if len(idx)<2: return np.nan
    # PSI = Im( sum_f conj(C(f)) * C(f+df) )
    val = np.sum(np.conj(C[idx[:-1]]) * C[idx[1:]])
    return float(np.imag(val))
