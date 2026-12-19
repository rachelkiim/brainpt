# Software environment

The versions the revision's numbers were computed with. `requirements-lock.txt`
is the full resolved set (53 packages, from `pip freeze`); `environment.yml` is
the same set as a conda environment.

## Pinned versions

| package | version |
|---|---|
| python | 3.10.11 (64-bit) |
| numpy | 2.2.6 |
| scipy | 1.15.3 |
| pandas | 2.3.3 |
| mne | 1.12.1 |
| pyprep | 0.9.0 |
| mne-icalabel | 0.9.0 |
| torch | 2.14.0+cpu |
| scikit-learn | 1.7.2 |
| statsmodels | 0.15.0 |
| h5py | 3.16.0 |
| openpyxl | 3.1.5 |
| fooof | 1.1.1 |
| matplotlib | 3.10.9 |

`torch` is the CPU build; no GPU is used anywhere in the pipeline.

## Installing

With conda:

```bash
conda env create -f environment/environment.yml
conda activate brainpt-r3
```

With pip, into a fresh Python 3.10 virtual environment:

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r environment/requirements-lock.txt
```

## The torch index

`torch==2.14.0+cpu` is a local-version build that is published on PyTorch's own
CPU index, not on PyPI. Both files therefore carry

    --extra-index-url https://download.pytorch.org/whl/cpu

Without it, installation fails with *No matching distribution found for
torch==2.14.0+cpu*. `torch` is required by `mne-icalabel`, which classifies ICA
components during preprocessing.
