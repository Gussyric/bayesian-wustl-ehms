# Code and results: Bayesian-network detection of cyber attacks on WUSTL-EHMS-2020

Supplementary material for "Bayesian Network-Based Detection of Cyber Attacks in Healthcare Wearable Cyber-Physical Systems" (Omario Guscott).

## Data
The dataset is not redistributed here. Download `wustl-ehms-2020_with_attacks_categories.csv` from the dataset authors
(Hady et al., 2020; https://research.engineering.wustl.edu/~jain/ehms/index.html) and place it in the folder you run the scripts from.
16,318 rows, 45 columns; rows are in capture order, which the time-block folds rely on.

## Environment
`pip install -r requirements.txt` (Python 3.11.8). Always run with `PYTHONHASHSEED=0`: the BIC hill-climbing search depends on
tie-breaking, and without a fixed hash seed it can return different structures on different runs. Random seed is 42 everywhere.

## Scripts (run from the data folder, in this order)
| Script | What it does | Main outputs (in `results/`) |
|---|---|---|
| `nb_baseline.py` | Naive Bayes baseline, single split; cleaning of identifier/constant columns | printed |
| `bn_structured.py` | First BIC-network and Naive Bayes comparison, single split | printed |
| `cv_compare.py` | Stratified 5-fold CV for Naive Bayes (continuous, top-10) and the BIC network, plus cutoff sweep | `cv_results.csv`, `threshold_sweep.csv`, `pr_curves.png`, `pinned_cv_compare.txt` |
| `error_analysis.py` | Recall by attack type, with and without biometric columns | `error_analysis.csv`, `pinned_error_analysis.txt` |
| `spoofing_noflgs.py` | Spoofing-versus-normal with the flag column removed; recall at fixed false-alarm rates | `spoofing_cv_results.csv`, `spoofing_fixed_fpr.csv`, `pinned_spoofing_noflgs.txt` |
| `tan_experiment.py` | Tree-augmented Naive Bayes versus Naive Bayes (`--also-full` adds the full dataset) | `tan_spoofing.csv`, `tan_full.csv` |
| `block_cv.py` | Random stratified folds versus 5 contiguous time-block folds, all seven Bayesian configurations, Spoofing-only and full dataset | `block_cv_results.csv`, `block_cv_folds.csv` (`pinned1.csv`, `pinned1_log.txt` are the pinned run) |
| `blackbox_cv.py` | Gradient-boosted-tree reference on identical rows, inputs and folds; self-check reruns the Naive Bayes models and compares 12 AUCs with `pinned1.csv` | `blackbox_cv_results.csv`, `blackbox_cv_folds.csv`, `blackbox_cv_by_type.csv`, `blackbox_log.txt` |
| `leakage_audit.py` | Leakage audit: AUC of SrcMac alone, Packet_num alone, and a forest on the cleaned columns, under random and time-block folds | `leakage_audit_log.txt` |

Typical commands: `PYTHONHASHSEED=0 python3 block_cv.py` (several minutes, needs pgmpy; `--skip-pgmpy` runs Naive Bayes only) and
`PYTHONHASHSEED=0 python3 blackbox_cv.py 2>&1 | tee blackbox_log.txt` (a few minutes, no pgmpy needed).

## Protocol summary
- Dropped columns: SrcMac, Packet_num, Sport, SrcAddr, DstAddr, DstMac, labels, and columns with one value; 30 input features remain.
- Within each fold: 4-bin quantile discretization and the top-10 mutual-information features are learned on the training part only.
- Folds: stratified 5-fold (shuffled, seed 42) and 5 contiguous blocks in capture order.
- BIC network: hill-climbing, at most 3 parents, BDeu prior (equivalent sample size 10). TAN: pgmpy `TreeSearch`, class node as parent of every feature.
- Metrics: AUC, average precision, recall at 1, 5 and 10% false-alarm rates, recall by attack type.

## Note on the leakage audit
`leakage_audit.py` was written after the paper's Figure 1 numbers were first produced interactively. The row-position test in the paper uses a
5-nearest-neighbour model, and the script reproduces it exactly: AUC 0.998 under random folds and 0.500 under time-block folds. The SrcMac test
(1.000) and the forest on cleaned columns plus row position (0.933) also agree. Two forest figures differ from the paper in the third decimal place: the
forest on cleaned columns gives 0.904 (paper 0.903), and a forest on row position alone gives 0.999 (the paper reports 0.998 for it as well). The forest settings used
in the original interactive run were not recorded, so these small differences could not be traced further. Output: `results/leakage_audit_log.txt`.

## License
The code in this repository is released under the MIT License (see `LICENSE`). The WUSTL-EHMS-2020 dataset is not part of this repository
and is governed by its authors' terms; cite Hady et al. (2020) if you use it.

## How to cite
Guscott, O. (2026). Bayesian Network-Based Detection of Cyber Attacks in Healthcare Wearable Cyber-Physical Systems [Code and results]. Benedict College.
