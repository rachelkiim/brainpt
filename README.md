# BrainPT

**BrainPT, a Cognitive Mini-Game App for Short-Form Video Use in Young Adults: Neural and Behavioral Pilot Study**

Yunjeong Jeong, Chaewon Kim, Sungmin Ha, Seoyoung Choi, Sanghoon Han · Department of Psychology, Yonsei University

Analysis code for the study. **Results are reported in the paper (JMIR Formative
Research, revised version); they are not repeated here.**

Tag [`v1.1-revision`](https://github.com/rachelkiim/brainpt/releases/tag/v1.1-revision)
is the code version that produced the numbers in the revised manuscript.

## Repository layout

| Path | Contents |
| --- | --- |
| `common/eeg/` | EEG preprocessing (`eeg_pipeline.py`, R3 rule), wPLI, entropy, marker/CSV loading, EEG statistics |
| `common/fnirs/` | fNIRS statistics and equivalence/retest analyses |
| `study1/` | Study 1 analyses (BART preprocessing notebook, F4 cluster correction and null variants) |
| `study2/` | Study 2 analyses (daily self-report, Firebase export, connectivity, block splits) |
| `config/` | `preprocessing_R3.yaml` — the preprocessing settings, written out for the record |
| `environment/` | Pinned software environment (`environment.yml`, `requirements-lock.txt`) |
| `paper_figures/` | Code that draws Figures 2–4 of the revised manuscript, with the figure-format gate |
| `verify/` | Recomputation and reproduction scripts |
| `CHANGES.md` | How the preprocessing rule changed between the submitted and revised versions |

## Installing the environment

The pinned environment is what the revision's numbers were computed with.

```bash
conda env create -f environment/environment.yml
conda activate brainpt-r3
```

Or with pip into a fresh Python 3.10 virtual environment:

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r environment/requirements-lock.txt
```

`environment/README.md` explains which versions are pinned and why.

## Participant data are not in this repository

No participant data are included — not in the working tree and not in any past
commit. The scripts expect data under `data/study1/` and `data/study2/`, which is
excluded by `.gitignore`. Data are available from the corresponding author on
reasonable request.

**Every script below therefore stops with a missing-path error on a fresh clone.**
That is expected.

## Run order

Preprocessing runs first; everything else reads its output.

1. **Preprocessing and quantification** — reproduces the revision's values under the R3 rule:

   ```bash
   python verify/recompute_all.py --rule R3 --out recompute_R3.csv
   ```

   It loads `common/eeg/eeg_pipeline.py`. Settings are listed in `config/preprocessing_R3.yaml`.

2. **Determinism check** — the same recording twice under R3 (must agree to machine
   precision) and under the published rule `P` as a positive control (must disagree):

   ```bash
   python verify/determinism_check.py --rule R3 --edf-dir data/01_raw --out run.csv
   ```

3. **Study-level analyses** — `common/eeg/reproduce_eeg.py`, `common/fnirs/reproduce_fnirs.py`,
   `common/fnirs/fnirs_statistics.py`, then the `study1/` and `study2/` scripts.

4. **Figures** — Figures 2–4 of the revised manuscript. The layout is fixed once at
   1200 px; the full-size version re-renders the same layout at higher resolution:

   ```bash
   cd paper_figures
   python fig_sub_F2.py _JMIR     # 1200 px version
   python fig_sub_F2.py           # full-size version
   python fig_sub_jmir_check.py   # format gate
   ```
