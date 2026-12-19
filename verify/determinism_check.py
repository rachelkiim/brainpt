# -*- coding: utf-8 -*-
"""
Step 3 of the recomputation instruction: is the pipeline reproducible?

    python determinism_check.py --rule R3 --out run.csv      # one run
    python determinism_check.py --compare a.csv b.csv        # compare two runs

The test only means something if it can fail, so it is run under two rules:

    R3   the rule the revision reports. Must agree to machine precision.
    P    the published rule, as a positive control. Must disagree, because
         `list(set(bads))[:3]` orders by string hash and Python randomises that
         per process.

Each run is a separate process with its own PYTHONHASHSEED. Comparing two runs
inside one process would hold the hash seed fixed and the published rule would
look reproducible, which is the error this check exists to avoid.

Study 2 visit 1, the 18 recordings in the EEG analysis sample. Output is one row
per participant x condition x channel x band, which is the level the published
numbers are built from -- agreeing on the 12 aggregate cells while differing per
channel would not be reproducibility.
"""
import argparse
import csv
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)            # this script lives in verify/

# 참가자 자료는 이 저장소에 들어 있지 않다. 없을 때 추적 역추적을 쏟아내는
# 대신 어디에 무엇을 두어야 하는지 알려 주고 멈춘다.
def _need_data(d=None):
    d = d or os.path.join(ROOT, "data")
    if not os.path.isdir(d):
        sys.stderr.write(
            "Data required to reproduce the analysis are not present.\n"
            "  expected at: %s\n"
            "Participant data are not included in this public repository; "
            "they are available from the corresponding author on reasonable "
            "request.\n" % d)
        sys.exit(2)

sys.path.insert(0, os.path.join(ROOT, "common", "eeg"))

MARKER_DIR = os.path.join(ROOT, "markers", "chronic_visit1_marker")
SAMPLE_CSV = os.path.join(ROOT, "data", "03_quantified", "chronic_eeg_combined.csv")
CAP_AUDIT = os.path.join(ROOT, "cap_audit.csv")
# Chronic baseline trimming, as the published pipeline used it.
TRIM_START, TRIM_END = 30, 20


def analysis_sample():
    with io.open(SAMPLE_CSV, encoding="utf-8-sig") as fh:
        return {r["participant"] for r in csv.DictReader(fh)}


def number_to_pseudonym():
    """From `cap_audit.csv`, which carries the mapping already checked in September.

    Deliberately not derived from initials: initials do not separate the two
    studies, which is how a Study 1 recording was once labelled `S2-02`.
    """
    out = {}
    with io.open(CAP_AUDIT, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["study"] == "chronic" and r["visit"] == "V1":
                out[int(r["num"])] = r["ini"]
    return out


def find_edfs(edf_dir):
    import re
    out = {}
    for f in sorted(os.listdir(edf_dir)):
        if not f.lower().endswith(".edf"):
            continue
        m = re.match(r"(?:\d{6}_)?(\d{3})_", f)
        if m:
            out[int(m.group(1))] = os.path.join(edf_dir, f)
    return out


def run(rule, edf_dir, out_path):
    import mne
    mne.set_log_level("ERROR")
    import eeg_pipeline as E
    from wpli_analysis import load_marker

    keep = analysis_sample()
    num2ps = number_to_pseudonym()
    edfs = find_edfs(edf_dir)

    rows, done, missing = [], 0, []
    for num in sorted(edfs):
        ps = num2ps.get(num)
        if ps is None or ps not in keep:
            continue
        mk = os.path.join(MARKER_DIR, "%s_marker.xlsx" % ps)
        if not os.path.exists(mk):
            missing.append(ps)
            continue
        cleaned, orig_n = E.run_preprocessing(edfs[num], rule=rule)
        db, _ = E.segment_and_compute_db(
            cleaned, orig_n, load_marker(mk),
            baseline_trim_start_sec=TRIM_START, baseline_trim_end_sec=TRIM_END)
        for cond in sorted(db):
            for ch in sorted(db[cond]):
                for band in sorted(db[cond][ch]):
                    rows.append(dict(rule=rule, participant=ps, condition=cond,
                                     channel=ch, band=band,
                                     dB=repr(float(db[cond][ch][band]))))
        done += 1
        print("  %-7s %s  blocks=%d" % (ps, rule, len(db)), flush=True)

    with io.open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rule", "participant", "condition",
                                           "channel", "band", "dB"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\n  %d recordings, %d rows -> %s" % (done, len(rows), out_path))
    if missing:
        print("  no marker file: %s" % sorted(missing))
    print("  PYTHONHASHSEED = %s" % os.environ.get("PYTHONHASHSEED", "(unset)"))
    return 0


def compare(path_a, path_b):
    def load(p):
        with io.open(p, encoding="utf-8-sig") as fh:
            return {(r["participant"], r["condition"], r["channel"], r["band"]):
                    float(r["dB"]) for r in csv.DictReader(fh)}

    a, b = load(path_a), load(path_b)
    shared = sorted(set(a) & set(b))
    only_a, only_b = set(a) - set(b), set(b) - set(a)
    diffs = np.array([abs(a[k] - b[k]) for k in shared])
    finite = diffs[np.isfinite(diffs)]
    exact = int((finite == 0.0).sum())

    print("=" * 74)
    print("%s  vs  %s" % (os.path.basename(path_a), os.path.basename(path_b)))
    print("=" * 74)
    print("  cells compared          %d" % len(shared))
    if only_a or only_b:
        print("  cells only in one run   %d / %d  <- the two runs do not even"
              % (len(only_a), len(only_b)))
        print("                              cover the same cells")
    if not len(finite):
        print("  no finite differences to compare")
        return 1
    print("  identical to the bit    %d / %d  (%.1f%%)"
          % (exact, len(finite), 100.0 * exact / len(finite)))
    print("  max |difference|        %.3e dB" % finite.max())
    print("  median |difference|     %.3e dB" % np.median(finite))
    worst = sorted(shared, key=lambda k: -abs(a[k] - b[k]))[:5]
    if finite.max() > 0:
        print("\n  largest disagreements")
        for k in worst:
            print("     %-7s %-11s %-5s %-6s  %+.6f vs %+.6f"
                  % (k[0], k[1], k[2], k[3], a[k], b[k]))
    reproducible = finite.max() == 0.0 and not (only_a or only_b)
    print("\n  VERDICT: %s" % ("reproducible to machine precision"
                               if reproducible else "NOT reproducible"))
    return 0 if reproducible else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["R3", "R1", "R2", "P"])
    ap.add_argument("--edf-dir")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    _need_data(getattr(a, "edf_dir", None))
    if a.compare:
        return compare(*a.compare)
    if not (a.rule and a.edf_dir and a.out):
        ap.error("--rule, --edf-dir and --out are required unless --compare")
    return run(a.rule, a.edf_dir, a.out)


if __name__ == "__main__":
    sys.exit(main())
