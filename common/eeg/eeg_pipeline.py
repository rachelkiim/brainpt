"""
R3 PREPROCESSING - the rule that produced the numbers in the REVISED manuscript
(JMIR Formative Research, revision 2026-12). Tag v1.1-revision.

DEFAULT_RULE = 'R3': bad channels are flagged by the nan/flat and deviation criteria
only; the correlation criterion is not run, and the old over-detection cap is gone.
Under R3 the pipeline is deterministic - repeated runs on the same recording give
identical values (see verify/determinism_check.py).

These values are NOT the values printed in the originally submitted manuscript
(2026-09). The submitted numbers came from an earlier rule whose bad-channel cap
kept three channels in `list(set(...))` order, which depends on the process hash
seed and therefore changed between runs. That instability is why the rule was
changed. See CHANGES.md.

Acute/Chronic EEG reprocessing pipeline, implemented to the
'EEG_preprocessing_method' specification.

Flow:
 1. Raw EDF load (14 EEG channels only)
 2. Filter 1-40 Hz
 3. Automatic bad-channel detection (pyprep NoisyChannels: flat / deviation / correlation)
 4. Common average reference
 5. ICA (extended infomax)
 6. ICLabel -> reject eye / muscle / line noise / channel noise at p >= 0.80
 7. Bad-channel interpolation
 8. Event reconstruction from the marker CSV (scale-factor correction)
 9. QC (minimum block length: 30 s default, 15 s for brainpt)
10. Baseline block trimming (drops the settling period and the end-of-block drift) - optional
11. Band power per band (Welch, window = min(1 s, block), 50% overlap)
12. dB = 10*log10(P_cond / P_baseline)
"""
import numpy as np
import mne
from scipy.signal import welch
mne.set_log_level('WARNING')

EEG_CHANNELS = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
BANDS = {'Delta': (1, 4), 'Theta': (4, 8), 'Alpha': (8, 12), 'Beta': (12, 30)}
MIN_BLOCK_SEC_DEFAULT = 30
MIN_BLOCK_SEC_BRAINPT = 15

# The final block of every Study 1 recording is stored as `suppression` in the
# marker files. That label was applied at collection and is wrong: the block was
# passive rest, as Figure 1B shows -- 5 min at visit 1, 3 min at visit 2 --
# and the experimenter has confirmed it. Raw marker files are not edited, so the
# correction is applied here, at the one point where a marker label becomes an
# analysis condition. Outputs and figure labels then agree.
#
# Study 1 only: Study 2's marker files carry no `suppression` block.
CONDITION_RENAME = {'suppression': 'resting'}


def canonical_condition(name):
    """The analysis condition name for a stored marker label.

    The lookup ignores case. All 17 Study 1 marker files were checked and spell
    the label in lower case, so this is not needed today; it is here because the
    alternative failure is silent -- a differently-cased label would pass
    through unmapped and reach the outputs under the wrong name.
    """
    s = str(name).strip()
    return CONDITION_RENAME.get(s.lower(), s)


MAX_INTERPOLATED = 3


def _severity_rank(nc, bads):
    """Order flagged channels by severity, descending. Deterministic.

    Ranking keys, in order of precedence:
      1. nan / flat  - no signal, must be interpolated
      2. bad_window_fractions from the correlation criterion, descending
         (fraction of windows where the channel's best correlation fell below 0.4)
      3. median_max_correlations from the correlation criterion, ascending
      4. channel name ascending - reached only when all three above tie

    Name order is only the last tie-break because sorting EPOC X channel names
    alphabetically yields AF3, AF4, F3 ... which front-loads frontal electrodes and gives
    an anatomically biased selection. The ranking must come from the data.
    """
    names = list(nc.ch_names_original)
    info = nc._extra_info.get("bad_by_correlation", {})
    frac = info.get("bad_window_fractions")
    medc = info.get("median_max_correlations")
    unusable = set(nc.bad_by_nan) | set(nc.bad_by_flat)

    def key(ch):
        i = names.index(ch) if ch in names else -1
        f = float(frac[i]) if (frac is not None and i >= 0) else 0.0
        m = float(medc[i]) if (medc is not None and i >= 0) else 1.0
        return (0 if ch in unusable else 1, -f, m, ch)

    return sorted(bads, key=key)


# The rule the revision reports. See `EEG전처리_규칙결정_2026-12-12.md`, fixed
# before any new number was produced.
#
#   R3      the correlation criterion is not used; deviation and flat only; no cap
#   R1      correlation used; when the cap fires, the 3 worst by severity rank
#   R2      correlation used; when the cap fires, remove nothing
#   P       the published behaviour, list(set(bads))[:3] -- NOT reproducible
#
# R1 and R2 exist for the MA2 sensitivity analysis and carry the same band-edge
# correction, so only the rule differs between them and R3.
DEFAULT_RULE = 'R3'
NONDETERMINISTIC_RULES = ('P',)


def detect_bad_channels(raw, line_noise_sd=4, rule=DEFAULT_RULE):
    """Channels to interpolate, under `rule`.

    Under R3 the correlation criterion is not run at all -- not run and then
    discarded, so pyprep's RANSAC is never invoked either. On this hardware that
    criterion measured electrode spacing rather than signal quality: it flagged
    channels in 27 of 27 recordings while deviation and flat flagged none, and
    T7 was flagged in all 27.
    """
    from pyprep import NoisyChannels
    nc = NoisyChannels(raw, random_state=97)
    nc.find_bad_by_nan_flat()
    nc.find_bad_by_deviation(deviation_threshold=line_noise_sd)

    if rule == 'R3':
        bads = sorted(set(nc.bad_by_nan) | set(nc.bad_by_flat) | set(nc.bad_by_deviation))
        if bads:
            print(f"  Bad by deviation/flat: {bads}")
        return bads                       # no cap: the cap existed for over-detection

    try:
        nc.find_bad_by_correlation()
    except Exception as e:
        print(f"  (correlation check skipped: {e})")
    flagged = set(nc.get_bads())
    if len(flagged) <= len(raw.ch_names) // 2:
        return sorted(flagged)
    print(f"  WARNING: {len(flagged)} channels flagged - over-detection")
    if rule == 'R2':
        return []
    if rule == 'R1':
        return _severity_rank(nc, flagged)[:MAX_INTERPOLATED]
    if rule == 'P':
        return list(flagged)[:MAX_INTERPOLATED]     # not reproducible, by construction
    raise ValueError(f"unknown rule {rule!r}")


def run_preprocessing(edf_path, seed=97, rule=DEFAULT_RULE):
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    raw.pick(EEG_CHANNELS)
    raw.set_channel_types({ch: 'eeg' for ch in EEG_CHANNELS})
    montage = mne.channels.make_standard_montage('standard_1020')
    raw.set_montage(montage, on_missing='warn')
    return run_preprocessing_from_raw(raw, seed=seed, rule=rule)


def run_preprocessing_from_raw(raw, seed=97, rule=DEFAULT_RULE):
    """The pipeline from an already-loaded Raw, whatever it was read from.

    One Study 2 recording has no EDF and is read from an EmotivPRO CSV through
    `csv_loader.load_emotivpro_csv_as_raw`; the published analysis read that
    participant the same way. Everything after loading is identical, so the
    loading step is the only thing that differs and it lives outside this
    function.
    """
    montage = mne.channels.make_standard_montage('standard_1020')
    orig_n_times = raw.n_times

    raw.filter(l_freq=1.0, h_freq=40.0, fir_design='firwin', verbose=False)

    bads = detect_bad_channels(raw, rule=rule)
    raw.info['bads'] = bads
    print(f"  Bad channels detected: {bads}")

    good_raw = raw.copy().drop_channels(bads) if bads else raw.copy()
    good_raw.set_eeg_reference('average', verbose=False)

    n_components = min(len(good_raw.ch_names) - 1, 10)
    ica = mne.preprocessing.ICA(n_components=n_components, method='infomax',
                                  fit_params=dict(extended=True), random_state=seed, max_iter=500)
    ica.fit(good_raw, verbose=False)

    try:
        from mne_icalabel import label_components
        nyquist = raw.info['sfreq'] / 2.0
        h_freq_wide = min(100.0, nyquist - 1.0)
        wide_raw = raw.copy().drop_channels(bads) if bads else raw.copy()
        wide_raw.filter(l_freq=1.0, h_freq=h_freq_wide, fir_design='firwin', verbose=False)
        wide_raw.set_eeg_reference('average', verbose=False)
        ic_labels = label_components(wide_raw, ica, method='iclabel')
        labels = ic_labels['labels']
        probs = ic_labels['y_pred_proba']
        exclude = [i for i, (l, p) in enumerate(zip(labels, probs))
                   if l in ('eye blink', 'muscle artifact', 'line noise', 'channel noise') and p >= 0.80]
        print(f"  ICLabel labels: {labels}")
        print(f"  Excluded components: {exclude}")
    except Exception as e:
        print(f"  ICLabel failed ({e}), skipping IC removal")
        exclude = []

    ica.exclude = exclude
    cleaned = good_raw.copy()
    ica.apply(cleaned, verbose=False)

    if bads:
        bad_raw = raw.copy().pick(bads)
        bad_raw.set_montage(montage, on_missing='warn')
        cleaned.add_channels([bad_raw], force_update_info=True)
        cleaned.info['bads'] = bads
        cleaned.interpolate_bads(reset_bads=True, verbose=False)
    cleaned.reorder_channels(EEG_CHANNELS)

    # Re-reference over all 14 channels. The average reference above was taken
    # over whatever channels survived detection, so in the published pipeline
    # the reference space differed between recordings -- 14 channels in one, 11
    # in another -- and band power depends on which channels entered that
    # average. Under R3 no channel is expected to be dropped, but this makes the
    # reference identical across recordings even when one is.
    cleaned.set_eeg_reference('average', verbose=False)

    return cleaned, orig_n_times


def run_preprocessing_split(edf_paths, seed=97, rule=DEFAULT_RULE):
    cleaned_parts = []
    orig_lens = []
    for p in edf_paths:
        c, orig_n = run_preprocessing(p, seed=seed, rule=rule)
        cleaned_parts.append(c)
        orig_lens.append(orig_n)

    merged = cleaned_parts[0].copy()
    if len(cleaned_parts) > 1:
        merged.append(cleaned_parts[1:])

    clean_offsets = [0]
    for c in cleaned_parts[:-1]:
        clean_offsets.append(clean_offsets[-1] + c.n_times)

    return merged, orig_lens, clean_offsets


# Band membership is half-open, [low, high), so a bin belongs to exactly one
# band. The published code used `>= low & <= high`, which at 1 Hz resolution put
# the 4, 8 and 12 Hz bins into two bands each -- Delta shared one of its four
# bins with Theta, Theta two of its five. The top band keeps its upper edge
# because nothing above 30 Hz is analysed and that bin would otherwise be
# dropped entirely.
BAND_TOP_HZ = 30


def band_mask(freqs, band):
    lo, hi = band[0], band[1]
    if hi >= BAND_TOP_HZ:
        return (freqs >= lo) & (freqs <= hi)
    return (freqs >= lo) & (freqs < hi)


def local_band_power(data_1ch, fs, band):
    data_1ch = np.asarray(data_1ch).flatten()
    if len(data_1ch) < fs:
        return np.nan
    win = min(int(fs), len(data_1ch))
    noverlap = win // 2
    freqs, psd = welch(data_1ch, fs=fs, nperseg=win, noverlap=noverlap)
    idx = band_mask(freqs, band)
    if not idx.any():
        return np.nan
    return psd[idx].mean()


# 마지막 segment_and_compute_db_multi 호출의 블록 경계(읽기 전용 용도).
LAST_EVENTS = []


def segment_and_compute_db_multi(cleaned_raw, per_file_orig_n, per_file_clean_offset,
                                   marker_rows_per_file, min_block_default=30, min_block_brainpt=15,
                                   baseline_trim_start_sec=0, baseline_trim_end_sec=0,
                                   split_blocks=None):
    """
    split_blocks: dict. For example {'shortform': 3} splits the 'shortform' block into three
    equal parts in time order and computes them additionally as 'shortform_p1',
    'shortform_p2', 'shortform_p3'. The whole-block 'shortform' result is kept as well.
    Used to inspect the time course within a block.
    """
    if split_blocks is None:
        split_blocks = {}
    fs = cleaned_raw.info['sfreq']
    data = cleaned_raw.get_data()
    ch_names = cleaned_raw.ch_names

    events = []
    for file_idx, marker_rows in enumerate(marker_rows_per_file):
        orig_n = per_file_orig_n[file_idx]
        if file_idx < len(per_file_clean_offset) - 1:
            file_clean_len = per_file_clean_offset[file_idx+1] - per_file_clean_offset[file_idx]
        else:
            file_clean_len = cleaned_raw.n_times - per_file_clean_offset[file_idx]
        scale_factor = file_clean_len / orig_n if orig_n > 0 else 1.0
        offset = per_file_clean_offset[file_idx]
        for lat, dur, typ in marker_rows:
            new_lat = offset + max(0, round(lat * scale_factor))
            new_dur = max(1, round(dur * scale_factor))
            if new_lat >= cleaned_raw.n_times:
                continue
            if new_lat + new_dur > cleaned_raw.n_times:
                new_dur = cleaned_raw.n_times - new_lat
            events.append({'type': canonical_condition(typ),
                           'start': new_lat, 'end': new_lat + new_dur})

    if baseline_trim_start_sec > 0 or baseline_trim_end_sec > 0:
        trim_start_samp = int(round(baseline_trim_start_sec * fs))
        trim_end_samp = int(round(baseline_trim_end_sec * fs))
        for ev in events:
            if ev['type'] == 'baseline':
                orig_len_sec = (ev['end'] - ev['start']) / fs
                new_start = ev['start'] + trim_start_samp
                new_end = ev['end'] - trim_end_samp
                if new_end <= new_start:
                    print(f"  WARNING: trimming would empty the baseline block "
                          f"(originally {orig_len_sec:.1f} s) - trimming skipped")
                    continue
                print(f"  baseline trim: {orig_len_sec:.1f} s -> {(new_end-new_start)/fs:.1f} s "
                      f"(head {baseline_trim_start_sec}s, tail {baseline_trim_end_sec}s removed)")
                ev['start'], ev['end'] = new_start, new_end

    valid_events = []
    for ev in events:
        remain_sec = (ev['end'] - ev['start']) / fs
        min_sec = min_block_brainpt if 'brainpt' in ev['type'] else min_block_default
        status = 'OK' if remain_sec >= min_sec else 'TOO_SHORT'
        print(f"  {ev['type']:12s} | remaining = {remain_sec:.2f} sec | {status}")
        if remain_sec >= min_sec:
            valid_events.append(ev)

    if not any(ev['type'] == 'baseline' for ev in valid_events):
        raise ValueError("baseline block missing or too short - dB normalization impossible")

    # Equal-part splits for the time-course view, appended to valid_events
    split_events = []
    for ev in valid_events:
        if ev['type'] in split_blocks:
            n = split_blocks[ev['type']]
            total_len = ev['end'] - ev['start']
            part_len = total_len // n
            for i in range(n):
                p_start = ev['start'] + i * part_len
                p_end = ev['start'] + (i + 1) * part_len if i < n - 1 else ev['end']
                split_events.append({'type': f"{ev['type']}_p{i+1}", 'start': p_start, 'end': p_end})
                print(f"  {ev['type']}_p{i+1}   | {(p_end-p_start)/fs:.1f} s segment (equal split)")
    valid_events = valid_events + split_events

    # 2026-12-15: F4 0.5 Hz 스펙트럼처럼 블록 원신호가 필요한 분석을 위해 이번
    # 호출의 블록 경계를 남긴다. 계산에는 관여하지 않는 가산적 기록이다.
    LAST_EVENTS[:] = [dict(e) for e in valid_events]

    results = {}
    for ev in valid_events:
        seg = data[:, ev['start']:ev['end']]
        cond_result = {}
        for i, ch in enumerate(ch_names):
            band_result = {}
            for band_name, band_range in BANDS.items():
                band_result[band_name] = local_band_power(seg[i], fs, band_range)
            cond_result[ch] = band_result
        results[ev['type']] = cond_result

    baseline = results['baseline']
    db_results = {}
    for cond, ch_data in results.items():
        if cond == 'baseline':
            continue
        db_results[cond] = {}
        for ch in ch_names:
            db_results[cond][ch] = {}
            for band_name in BANDS:
                p_cond = ch_data[ch][band_name]
                p_base = baseline[ch][band_name]
                if np.isnan(p_cond) or np.isnan(p_base) or p_base == 0:
                    db_results[cond][ch][band_name] = np.nan
                else:
                    db_results[cond][ch][band_name] = 10 * np.log10(p_cond / p_base)

    return db_results, results


def segment_and_compute_db(cleaned_raw, orig_n_times, marker_rows, min_block_default=30, min_block_brainpt=15,
                             baseline_trim_start_sec=0, baseline_trim_end_sec=0, split_blocks=None):
    return segment_and_compute_db_multi(
        cleaned_raw,
        per_file_orig_n=[orig_n_times],
        per_file_clean_offset=[0],
        marker_rows_per_file=[marker_rows],
        min_block_default=min_block_default,
        min_block_brainpt=min_block_brainpt,
        baseline_trim_start_sec=baseline_trim_start_sec,
        baseline_trim_end_sec=baseline_trim_end_sec,
        split_blocks=split_blocks,
    )
