# Cross-Study Sign Reversals Are Common but Confined to Weak Features: An Empirical-Bayes Analysis

Reproducibility code for the paper by **Asifur Rahaman**
([ORCID 0009-0005-0653-7970](https://orcid.org/0009-0005-0653-7970)).

## Overview

A *cross-study sign reversal* occurs when a feature's class effect is positive in one study
and negative in another. The paper estimates, for every feature, the empirical-Bayes posterior
probability of a practical reversal: per-study Welch statistics are mapped to normal scores,
their joint distribution is estimated by a multivariate Kiefer–Wolfowitz nonparametric
maximum-likelihood estimator (NPMLE), and the posterior probabilities define a Bayesian FDR
rule and the penalty of a reversal-aware ridge classifier (**EBRR**).

This repository contains a single script, `cross_study_sign_reversals.py`, that

- downloads six public multi-study tasks from fixed commits and verifies them by SHA-256;
- runs the numerical checks of the formal properties (Section 7.1);
- runs the empirical-Bayes calibration and power study (Section 7.2);
- builds the real-data reversal atlas with a within-class permutation null (Section 7.3);
- runs the leakage-controlled leave-one-study-out benchmark of eleven methods over 24 held-out
  studies and two preprocessing modes, with the permuted-label control (Sections 7.4–7.6);
- prints every table and draws both figures, and ends with a JSON summary of all reported numbers.

## Quick start

```bash
git clone https://github.com/asif1424/cross-study-sign-reversals.git
cd cross-study-sign-reversals
pip install -r requirements.txt
python cross_study_sign_reversals.py
```

Options (environment variables):

| Variable | Effect |
|---|---|
| `RUN_LEVEL=quick` | Smoke test: two tasks, one seed, fewer permutations (about 2 minutes) |
| `FIG_DIR=figures` | Also save Figures 1 and 2 as PNG files in `figures/` |

In Google Colab, upload the script and run `!python cross_study_sign_reversals.py` in a cell.
An internet connection is needed to download the data.

## Figures

Both figures below were produced by the verified full run (`FIG_DIR=figures`).

**Figure 1.** Mean empirical-Bayes reversal probability by decile of pooled predictive strength |t|
in each task (study-standardised data). The dashed line is the mean prior reversal mass under the
within-class permutation null.

![Figure 1: reversal probability by decile of predictive strength](figures/figure1_reversal_atlas.png)

**Figure 2.** Leave-one-study-out AUC for every held-out study (top: transductive study-wise
standardisation; bottom: inductive). The horizontal line marks chance level.

![Figure 2: leave-one-study-out AUC per held-out study](figures/figure2_loso_auc.png)

## Data

All data are public and are downloaded at run time from fixed commits:

| Task (Table 1) | Source | File |
|---|---|---|
| prostate-NvsP, prostate-PvsM | R package MetaPCA | `prostate.rda` |
| glioma-AAvsGBM | R package MetaQC | `brain.rda` |
| autism-batch | R package bapred | `autism.rda` |
| t2d-metagenome, cirrhosis-sex-age | MetAML collection (Pasolli et al., 2016) | `abundance.txt.bz2` |

SHA-256 checksums of the downloaded files:

```
abundance.txt.bz2  64b505c930c8801debef1e95202699c13acf8a44f99ebb0700a4622f60ddcc16
autism.rda         b212a4d985b22d9ff14cbacf7818c71d05abc8b4832c68157963398f6a36d0ce
brain.rda          486bd3dea95949d6766d025c405cbae62bf4d9cb88b511adb84b66791b95746c
prostate.rda       0c3107671207db3105ebf4eb39d0a48959d67d4019f68d4d8c1f2ba3ec1b5370
```

The script prints these checksums at the start of every run, so a change in any source file
is immediately visible.

## What the script reproduces

| Step in script | Content | Paper |
|---|---|---|
| 0 | Configuration and tuning grids | Sections 5.3, 6.2 |
| 1 | Data download, preprocessing, task summary | Section 6.1, Table 1 |
| 2 | Normal scores, NPMLE by EM, reversal probabilities, EBRR objective | Section 4 (Eqs. 1–8), Section 5.1 (Eqs. 9–10) |
| 3 | Numerical checks of the formal properties | Section 7.1; Propositions 1, 3–6 |
| 4 | The eleven methods | Algorithm 1, Table 2 |
| 5 | Leave-one-study-out benchmark (168 outer splits) | Section 6.2 |
| 6 | Statistical tools: hierarchical bootstrap, Holm, Bayesian signed-rank | Section 6.4 |
| 7 | Prediction results | Section 7.4–7.5; Tables 6–11; Figure 2 |
| 8 | Permuted-label leakage control | Section 7.6 |
| 9 | Reversal atlas | Section 7.3; Tables 4–5; Figure 1 |
| 10 | Calibration and power | Section 7.2; Table 3 |
| 11 | JSON summary of all reported numbers | all sections |

In Step 3, the printed labels map to the paper as follows: `P1` → Proposition 3,
`EB EM log-likelihood monotone` and the `EB toy` rows → Proposition 1, `P3` → Proposition 4,
`P4` → Proposition 6, `P5` → Proposition 5.

## Runtime

The full run took **19 minutes** on a 2-core CPU in the verified run (benchmark 16 minutes,
reversal atlas and calibration study about 3 minutes). Methods are fitted in parallel on all
available cores, so more cores make it faster. The quick mode (`RUN_LEVEL=quick`) takes
about 2 minutes.

## Reproducibility notes

- All inner cross-validation splits, bootstrap resamples, permutations and simulations use
  fixed seeds.
- `expected_output.txt` is the complete output of a verified full run. It was produced with
  Python 3.13, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 and scikit-learn 1.8.0, and agrees with
  the paper in Table 1, the numerical checks of Section 7.1, Tables 3–6, 8 and 11, the
  Friedman statistics, the leakage control of Section 7.6, and every row of Table 7 except
  Lasso-LR (see the next point).
- **Use scikit-learn 1.6 to 1.8.** scikit-learn 1.9 changes the random-forest results (for
  example, the transductive autism AUC of RF becomes 0.541 instead of 0.507). Versions 1.6.1,
  1.7.2 and 1.8.0 reproduce the paper's random-forest numbers exactly, and `requirements.txt`
  pins this range. All other methods give the same results under 1.9.
- The Lasso-LR baseline uses scikit-learn's liblinear solver, whose internal shuffling is not
  seeded, so its AUCs can vary in the third decimal between runs (paper, Section 8). No
  conclusion depends on this baseline.
- Results can also differ slightly across versions of NumPy, SciPy and scikit-learn through
  floating-point differences in the solvers.
- Nothing is written to disk unless `FIG_DIR` is set.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{rahaman_cross_study_reversals,
  author  = {Rahaman, Asifur},
  title   = {Cross-Study Sign Reversals Are Common but Confined to Weak Features:
             An Empirical-{B}ayes Analysis},
  year    = {2026},
  note    = {Preprint}
}
```

Please also cite the original data sources listed in Section 6.1 of the paper.
GitHub shows a **Cite this repository** button generated from `CITATION.cff`.

## License

Code released under the MIT License. See [`LICENSE`](LICENSE). The data are not redistributed
here; they remain under the terms of their original sources.

## Contact

Asifur Rahaman · asifurrahaman1223@gmail.com
