# CHANGES

## R3 — the rule behind the revised manuscript (tag `v1.1-revision`)

| | Submitted (2026-09) | R3 (revision, 2026-12) |
| --- | --- | --- |
| Bad-channel criteria | nan/flat + deviation + **correlation** | nan/flat + deviation only |
| Deviation threshold | 4 | 4 |
| Over-detection cap | keep 3 of the flagged channels, chosen in `list(set(...))` order | **no cap** |
| Reproducible across runs | **no** — the cap's order follows the process hash seed | **yes** |
| Band edges | closed intervals | half-open `[low, high)`, beta `[12, 30]` |
| Welch window | 1 s | 1 s (unchanged) |

`common/eeg/eeg_pipeline.py` in this tag is the R3 implementation
(`DEFAULT_RULE = 'R3'`). The revision's numbers were produced by
`verify/recompute_all.py --rule R3`, which loads that module.

The preprocessing settings are written out in `config/preprocessing_R3.yaml`.
That file is documentation: the pipeline holds its values in code, so if the two
disagree the code is what ran.

## Why the rule changed

The submitted analysis capped bad-channel detection at three channels and kept
them in `list(set(...))` order. `set` iteration order depends on the process hash
seed, which `random_state=97` does not reach. The surviving three therefore
changed between runs, and because flagged channels are reconstructed by
spherical-spline interpolation, the band-power values moved with them.

Across the 18 study-2 participants the cap fired for 14, and all 14 selected a
different triple on each of three runs. The 12 condition x band values moved by
0.38 dB on average and 0.84 dB at most.

R3 removes the cap and drops the correlation criterion, which on a 14-channel
montage flags channels for resembling their neighbours rather than for artifact.

## Determinism check

`verify/determinism_check.py` runs the same recording twice under R3, which must
agree to machine precision, and under the submitted rule `P` as a positive
control, which must disagree. A check that cannot fail would prove nothing, so
both are run.

Three separate processes, study 2 visit 1, three participants.

**R3 — identical on every run**

| Participant | Selected (all 3 runs) | Short-form alpha dB |
| --- | --- | --- |
| S2-11 | P8, T7, T8 | −3.1616015527 |
| S2-04 | P8, T7, F7 | −3.5038246021 |
| S2-14 | P8, T7, P7 | −4.3001102394 |

**`P` (submitted rule) — different on every run**

| Participant | Run 1 | Run 2 | Run 3 | alpha dB range |
| --- | --- | --- | --- | --- |
| S2-11 | FC5, F7, O2 | P7, AF3, FC5 | AF3, F8, T7 | −2.82 to −2.90 |
| S2-04 | FC5, F4, F7 | P7, AF3, FC5 | AF3, F8, T7 | −3.80 to −3.89 |
| S2-14 | FC5, F4, F7 | P7, FC5, AF4 | F8, T7, P8 | −4.24 to −4.74 |

Setting `PYTHONHASHSEED` pins `P`'s ordering, but it does not recover the
particular draw behind the submitted numbers.
