# -*- coding: utf-8 -*-
"""
Full recomputation under a chosen rule. Step 4 of the recomputation instruction.

    python recompute_all.py --rule R3 --out recompute_R3.csv

Covers Study 1 and Study 2, both visits: 53 recordings. Writes one row per
recording x condition x channel x band, which is the level everything else is
built from.

Three recordings need something other than "read the EDF":

  S1-13 visit 1   two EDF files, markers in `_part1` / `_part2`; the pipeline's
                  `run_preprocessing_split` concatenates them and rebuilds the
                  event latencies per file.
  S2-04 visit 2   no EDF exists anywhere. Read from the EmotivPRO CSV through
                  `csv_loader`, which is what the published analysis did --
                  established by reproducing all 168 of its published cells to
                  0.000000 dB with the F3+FC5+O1 interpolation set.
  everything else a single EDF.

`split_blocks={'shortform': 3}` is passed wherever a single `shortform` block
exists, because Figure 2D needs the viewing block in thirds. Study 1 visit 2
already has three separate short-form blocks and needs no splitting.
"""
import argparse
import csv
import io
import os
import re
import sys
import zipfile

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

# Raw recordings are not in this repository. --raw-dir says where the per-study
# zips are; --s2-04-v2-csv gives the one session delivered as an EmotivPRO CSV
# export instead of an EDF. Recording filenames are not hardcoded here, because
# the vendor's exports embed participant identifiers in the filename.
DL = None               # set from --raw-dir in main()
S2_04_V2_CSV = None     # set from --s2-04-v2-csv in main()
WORK = os.path.join(ROOT, "_recompute_edf")
TRIM_START, TRIM_END = 30, 20

JOBS = [
    # (study, visit, zip, marker dir, split_blocks)
    ("acute",   "V1", "EEG_acute_v1.zip",   "acute_visit1_marker",   {"shortform": 3}),
    ("acute",   "V2", "EEG_acute_v2.zip",   "acute_visit2_marker",   None),
    ("chronic", "V1", "EEG_chronic_v1.zip", "chronic_visit1_marker", {"shortform": 3}),
    ("chronic", "V2", "EEG_chronic_v2.zip", "chronic_visit2_marker", {"shortform": 3}),
]


def analysis_sample():
    p = os.path.join(ROOT, "data", "03_quantified", "chronic_eeg_combined.csv")
    with io.open(p, encoding="utf-8-sig") as fh:
        return {r["participant"] for r in csv.DictReader(fh)}


def recording_number(study, pseudonym):
    """Visit-1 file number for a participant. Visit 2 adds 100.

    Study 1 numbers its files by the participant number, checked against all 25
    mapped recordings. **Study 2 does not**: file 001 is S2-02 and file 002 is
    S2-01. Taking the number from the pseudonym, which is right for Study 1,
    silently swapped those two participants' recordings and markers through the
    whole Study 2 recomputation.

    So Study 2 is looked up, not derived. Two independent sources agree on the
    mapping -- `cap_audit.csv` and the participant ids in
    `data/02_preprocessed/chronic_V*_absolute_power.csv`, which carry it as
    `NNN_S2-MM` -- and they match on all 18 analysed recordings.
    """
    if study == "acute":
        return int(pseudonym.split("-")[1])
    return _chronic_numbers()[pseudonym]


_CHRONIC_CACHE = {}


def _chronic_numbers():
    if _CHRONIC_CACHE:
        return _CHRONIC_CACHE
    import re
    p = os.path.join(ROOT, "data", "02_preprocessed",
                     "chronic_V1_absolute_power.csv")
    with io.open(p, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            m = re.match(r"(\d{3})_(S2-\d+)", r["participant"])
            if m:
                _CHRONIC_CACHE[m.group(2)] = int(m.group(1))
    with io.open(os.path.join(ROOT, "cap_audit.csv"), encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["study"] != "chronic":
                continue
            got = _CHRONIC_CACHE.get(r["ini"])
            if got is not None and got != int(r["num"]):
                raise RuntimeError("chronic number mapping disagrees for %s: "
                                   "%s vs %s" % (r["ini"], got, r["num"]))
    return _CHRONIC_CACHE


def extract(zip_name):
    """EDFs to a working folder, once. Returns {number: path}."""
    os.makedirs(WORK, exist_ok=True)
    sub = os.path.join(WORK, zip_name.replace(".zip", ""))
    os.makedirs(sub, exist_ok=True)
    z = zipfile.ZipFile(os.path.join(DL, zip_name))
    out = {}
    for x in z.namelist():
        if not x.lower().endswith(".edf"):
            continue
        base = os.path.basename(x)
        m = re.search(r"(?:\d{6}_)?(\d{3})_[A-Za-z]", base)
        if not m:
            continue
        dst = os.path.join(sub, base)
        if not os.path.exists(dst):
            with z.open(x) as s, io.open(dst, "wb") as f:
                f.write(s.read())
        out.setdefault(int(m.group(1)), []).append(dst)
    return out


def markers_for(marker_dir):
    """{pseudonym: [marker paths in part order]}"""
    d = os.path.join(ROOT, "markers", marker_dir)
    out = {}
    unmatched = []
    for f in sorted(os.listdir(d)):
        if "intervalMarker" in f:
            continue                      # 보조 파일, 블록 정의가 아님
        stem = None
        for ext in ("_marker.xlsx", "_marker.csv"):
            if f.endswith(ext):
                stem = f[:-len(ext)]
                break
        if stem is None:
            unmatched.append(f)
            continue
        ps = stem.split("_part")[0]
        out.setdefault(ps, []).append(os.path.join(d, f))
    # 게이트: 마커처럼 보이는데 못 읽은 파일이 있으면 조용히 넘어가지 않는다.
    # 2026-12-14 이전 판은 "_marker.xlsx" 만 받아 S1-03 의 .csv 마커를 말없이
    # 버렸고, 그 참가자가 acute V1 전 산출물에서 빠졌다.
    if unmatched:
        raise RuntimeError("markers/%s 에서 해석하지 못한 파일: %s"
                           % (marker_dir, ", ".join(unmatched)))
    for ps, paths in out.items():
        out[ps] = sorted(paths)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="R3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-done", help="carry over finished rows from this CSV")
    ap.add_argument("--jobs", help="limit scope, e.g. acute:V2,chronic:V1")
    ap.add_argument("--raw-dir", default=os.path.join(ROOT, "data", "01_raw"),
                    help="directory holding the per-study recording zips")
    ap.add_argument("--s2-04-v2-csv",
                    help="EmotivPRO CSV export for the one session not delivered "
                         "as EDF (study 2, participant S2-04, visit 2)")
    a = ap.parse_args()
    global DL, S2_04_V2_CSV
    DL, S2_04_V2_CSV = a.raw_dir, a.s2_04_v2_csv
    _need_data(DL)

    import mne
    mne.set_log_level("ERROR")
    import eeg_pipeline as E
    from wpli_analysis import load_marker

    done, carried = set(), []
    if a.skip_done and os.path.exists(a.skip_done):
        with io.open(a.skip_done, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                done.add((r["study"], r["visit"], r["participant"]))
                carried.append(r)
        print("carrying over %d rows for %d recordings"
              % (len(carried), len(done)))

    keep2 = analysis_sample()
    rows, failed = [], []

    want = None
    if a.jobs:
        want = {tuple(s.split(':')) for s in a.jobs.split(',')}
        print('scope limited to %s' % sorted(want))

    for study, visit, zname, mdir, split in JOBS:
        if want is not None and (study, visit) not in want:
            continue
        edfs = extract(zname)
        marks = markers_for(mdir)
        print("\n=== %s %s : markers for %d participants ===" % (study, visit, len(marks)),
              flush=True)
        for ps in sorted(marks):
            if study == "chronic" and ps not in keep2:
                continue
            if (study, visit, ps) in done:
                continue
            mk_paths = marks[ps]
            num = recording_number(study, ps) + (0 if visit == "V1" else 100)
            try:
                if study == "chronic" and visit == "V2" and ps == "S2-04":
                    # `csv_loader` lives in published/ and only loads data; the
                    # rule is applied afterwards by the deterministic pipeline,
                    # so this does not reintroduce the published rule.
                    sys.path.insert(0, os.path.join(ROOT, "common", "eeg"))
                    from csv_loader import load_emotivpro_csv_as_raw
                    if not S2_04_V2_CSV:
                        sys.stderr.write(
                            "This session was delivered as an EmotivPRO CSV export, "
                            "not an EDF. Pass its path with --s2-04-v2-csv.\n")
                        sys.exit(2)
                    raw = load_emotivpro_csv_as_raw(S2_04_V2_CSV)
                    cleaned, orig_n = E.run_preprocessing_from_raw(raw, rule=a.rule)
                    db, _ = E.segment_and_compute_db(
                        cleaned, orig_n, load_marker(mk_paths[0]),
                        baseline_trim_start_sec=TRIM_START,
                        baseline_trim_end_sec=TRIM_END, split_blocks=split)
                    src = "csv"
                elif len(mk_paths) > 1:
                    files = sorted(edfs.get(num, []))
                    if len(files) != len(mk_paths):
                        raise RuntimeError("%d EDF for %d marker parts"
                                           % (len(files), len(mk_paths)))
                    merged, orig_lens, offsets = E.run_preprocessing_split(
                        files, rule=a.rule)
                    db, _ = E.segment_and_compute_db_multi(
                        merged, per_file_orig_n=orig_lens,
                        per_file_clean_offset=offsets,
                        marker_rows_per_file=[load_marker(m) for m in mk_paths],
                        baseline_trim_start_sec=TRIM_START,
                        baseline_trim_end_sec=TRIM_END, split_blocks=split)
                    src = "edf x%d" % len(files)
                else:
                    files = sorted(edfs.get(num, []))
                    if not files:
                        raise RuntimeError("no EDF for number %s" % num)
                    cleaned, orig_n = E.run_preprocessing(files[0], rule=a.rule)
                    db, _ = E.segment_and_compute_db(
                        cleaned, orig_n, load_marker(mk_paths[0]),
                        baseline_trim_start_sec=TRIM_START,
                        baseline_trim_end_sec=TRIM_END, split_blocks=split)
                    src = "edf"
            except Exception as e:
                failed.append((study, visit, ps, str(e)))
                print("  %-7s %-4s FAILED  %s" % (ps, visit, e), flush=True)
                continue

            for cond in sorted(db):
                for ch in sorted(db[cond]):
                    for band in sorted(db[cond][ch]):
                        rows.append(dict(rule=a.rule, study=study, visit=visit,
                                         participant=ps, condition=cond,
                                         channel=ch, band=band,
                                         dB=repr(float(db[cond][ch][band]))))
            print("  %-7s %-4s ok (%s) blocks=%s" % (ps, visit, src, len(db)), flush=True)

    rows = carried + rows
    keys = ["rule", "study", "visit", "participant", "condition", "channel", "band", "dB"]
    with io.open(a.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\n%d rows -> %s" % (len(rows), a.out))
    if failed:
        print("FAILED %d:" % len(failed))
        for f in failed:
            print("   %s" % (f,))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
