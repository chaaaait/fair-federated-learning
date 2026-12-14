# Personalisation under differential privacy in cross-silo federated learning

Code and results for two papers by Chaitanya Patil, Aprark, Tanishq Jain and Dr. Kalaavathi B (VIT Vellore):

- **Course paper** (Team T16, Project 20, October 2026): *"A Controlled Comparison of Personalisation Mechanisms for
  Fairness in Differentially Private Federated Learning"*. It uses one setting for every mechanism (the "main
  protocol"). The manuscript is a Word file and is not in the repo; its figures and `refs.bib` are in `paper/`.
- **Journal version** (in preparation): `paper_journal/` (LaTeX). Every mechanism, and the local-only baseline, is
  tuned on validation data, the learning rate is re-tuned at each privacy budget, and it adds ACSIncome (51 US
  states), more partition draws and a likelihood-ratio membership-inference audit (LiRA).

**Question.** Differential privacy (DP) hurts some federated clients much more than others, and personalisation is
often proposed to soften that cost. We compare **fine-tuning, Per-FedAvg (meta-learning), IFCA-style clustering,
FedPer (parameter decoupling) and MR-MTL** with local-only training and DP-FedAvg (and, in the course paper, the
q-FFL fairness objective), with every client answering the same private queries, so every method ends at the
**same (ε, δ)**.

## Results
**Journal version.** Every number in `paper_journal/` is in `results/journal_facts.txt`, which
`scripts/journal_facts.py` regenerates from the run files. 1,429 runs, all finished, took 148.9 GPU hours on a
GTX 1650 (139.8 h CIFAR-10, 8.8 h ACSIncome, 0.4 h Adult); all 980 private runs with noise end within their
(ε, δ) budget. A summary will be added here when the journal version is final.

<details>
<summary><b>Course paper results (October 2026, main protocol, not tuned)</b></summary>

These results use one setting for every mechanism. The journal version tunes each mechanism and the local-only
baseline, which changes some of these conclusions.

CIFAR-10, 20 clients (Dirichlet α = 0.3), per-example DP-SGD. 392 runs, 0 failed, 251 private runs all within budget,
47.2 GPU hours (GTX 1650). At ε = 2 (mean ± SD over five seeds):

| Mechanism | Mean acc. (%) | Worst-10% acc. (%) | Jain | Gain vs DP-FedAvg (pts) | Total MB |
|---|---|---|---|---|---|
| DP-FedAvg (global) | 27.8 ± 1.6 | 12.5 ± 4.5 | 0.875 | — | 905 |
| Fine-tuning | 51.9 ± 0.6 | 36.2 ± 1.5 | 0.951 | +24.0 | 814 |
| Local only | 56.0 ± 0.5 | 37.9 ± 1.3 | 0.960 | +28.2 | 0 |
| Per-FedAvg | 49.7 ± 1.1 | 32.1 ± 3.1 | 0.939 | +21.9 | 905 |
| Clustered (IFCA) | 43.5 ± 2.2 | 26.3 ± 5.0 | 0.945 | +15.7 | 1809 |
| FedPer | 53.6 ± 0.9 | 37.4 ± 1.4 | 0.956 | +25.7 | 896 |
| MR-MTL (λ on validation) | 55.7 ± 0.5 | 37.9 ± 1.3 | 0.959 | +27.9 | 905 |

- **Cost of DP, in steps** (FedAvg, seeds 0–2): 200 → 40 non-private rounds costs 19.5 pts of mean accuracy, clipping
  to C = 1 without noise a further 10.9, the noise at ε = 2 only 2.1. With the same 200 rounds, ε = 2 still costs 26.2 pts
  (mean) and 28.1 pts (worst-10%). Clipping costs local-only training 2.2 pts and FedPer 7.2.
- **DP removes the benefit of federation under strong label skew:** without DP FedPer beats local-only training (76.4% vs
  71.3%, 200 rounds); under DP local-only training is ahead at every budget (paired difference at ε = 2: +2.4 pts, 95% CI
  1.6–3.2, all five seeds), also with 80/200 private rounds, C = 8 and the learning rate picked on validation. MR-MTL
  (Liu et al. 2022) picks almost no federation (λ = 0.01). With milder skew (α = 1.0) FedPer keeps a small lead (40.4% vs 39.1%).
- Below ε = 1, fine-tuning and Per-FedAvg lose the least accuracy per unit ε and keep the worst clients highest.
- q-FFL does not lift the weakest clients at any constant L (best: L = 0.01/η, 22.8% mean at ε = 2, worst-10% 1.5%).
- Membership-inference AUC stays at 0.499–0.509 for all private runs; without DP (200 rounds) it reaches 0.660 for local-only.

</details>

## What is measured
| Group | Metrics |
|---|---|
| Utility | mean client accuracy; gain over the DP global model and over tuned local-only training |
| Fairness | worst-10% and worst-25% client accuracy, SD and variance across clients, Jain's index; demographic-parity and equal-opportunity gaps (Adult and ACSIncome, by sex) |
| Privacy | ε and δ (Opacus RDP accountant); LiRA membership inference (AUC, true-positive rate at 1% and 0.1% false-positive rate); loss-threshold attack (AUC / accuracy / advantage) |
| Cost | MB per round and total, seconds per round, peak GPU memory, DP time overhead |

## Setup (Windows, PowerShell; tested on a GTX 1650 4 GB)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .            # pfl importable everywhere (needed by the Flower demo)
.venv\Scripts\python tests\test_cpu.py          # ~2 min, synthetic data, no download
```
Exact versions: `requirements-lock.txt` and `env.txt`. Linux/macOS: use `.venv/bin/python` and `/` paths.

## Reproduce

### Data
`scripts\dataset_stats.py` downloads CIFAR-10 and UCI Adult. ACSIncome (2018, OpenML data set 43136) is one file:
```powershell
New-Item -ItemType Directory -Force data\acs | Out-Null
curl.exe -L -o data\acs\acsincome_2018.parquet https://data.openml.org/datasets/0004/43136/dataset_43136.pq
Get-FileHash data\acs\acsincome_2018.parquet    # SHA256 2B627B6D2B0A72138B76430C640353EFF2F32578E46CD96EF7E1B91CED688256
```

If the CIFAR-10 download fails with `CERTIFICATE_VERIFY_FAILED` (seen with Python's SSL store on Windows), fetch the
archive with the system `curl` instead; torchvision checks its md5 and extracts it on the next run:
`curl.exe -L -o data\cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`

### Experiments
```powershell
.venv\Scripts\python scripts\dataset_stats.py   # downloads CIFAR-10 + UCI Adult; dataset table + partition plot
.venv\Scripts\python scripts\smoke.py           # Gate 1: GPU, gradients, every method, accountant, timing
.venv\Scripts\python scripts\sweep.py           # all experiments in configs\queue.yaml (resumable)
.venv\Scripts\python scripts\status.py          # progress + ETA
```
One run: `.venv\Scripts\python scripts\run.py --method fedper --eps 2 --seed 0`

Hyperparameters live in one place: `configs/base.yaml`. The experiment list is `configs/queue.yaml`. Every finished
run writes one JSON file to `results\runs\` (committed), so all tables and figures can be rebuilt without re-running
the sweep.

### Journal version: numbers and figures
```powershell
.venv\Scripts\python scripts\aggregate.py        # summary CSVs (also used by the sync-frequency figure)
.venv\Scripts\python scripts\select_wp1.py       # tuned picks on validation    -> results\wp1_selection.csv
.venv\Scripts\python scripts\wp3_map.py          # label skew x clients map     -> results\wp3_map.csv
.venv\Scripts\python scripts\lira.py             # LiRA audit                   -> results\lira.csv
.venv\Scripts\python scripts\journal_facts.py    # every number in the paper    -> results\journal_facts.txt
.venv\Scripts\python scripts\journal_figures.py  # main-text figures            -> paper_journal\figures
```
`lira.py` needs the per-record attack scores in `results\lira\*.npz` (33 MB, written by the sweep, not in the repo);
its output `results\lira.csv` is committed. Comments in the LaTeX source (`% facts ...`) point to the section of
`journal_facts.txt` that holds each number. The appendix figures come from `scripts\figures.py` (`paper\figures`).

### Course paper: figures and tables
```powershell
.venv\Scripts\python scripts\aggregate.py       # results\summary_*.csv, eps_slopes.csv, recommended.csv, sanity.txt
.venv\Scripts\python scripts\figures.py         # paper\figures\*.pdf|png, results\tables\*.tex
```

| Paper item | File(s) | Script | Data |
|---|---|---|---|
| Fig. A1 partition | `paper/figures/partition_*` | `scripts\dataset_stats.py` | `results/dataset_stats.json` |
| Fig. 1 system diagram | `paper/figures/architecture.*` | `scripts\architecture.py` | — |
| Fig. 2 non-private convergence | `nonprivate_convergence` | `scripts\figures.py` | `results/curves_nonprivate.csv` |
| Fig. 3 DP-FedAvg / fine-tuning vs ε | `m1_accuracy_vs_eps` | `scripts\figures.py` | `results/summary_table.csv`, `summary_converged.csv` |
| Fig. 4 cost of DP in steps | `cost_of_dp_steps` | `scripts\figures.py` | `results/cost_decomposition.csv` |
| Figs. 5–6 mechanisms at ε₀, privacy sweep | `m2_mechanisms_at_eps0`, `m2_accuracy_vs_eps_all` | `scripts\figures.py` | `results/summary_table.csv` |
| Fig. 7 q-FFL vs constant L | `m3_qffl_L_sweep` | `scripts\figures.py` | `results/summary_table.csv` |
| Fig. A2 membership inference | `privacy_mia_vs_eps` | `scripts\figures.py` | `results/summary_table.csv` |
| Fig. A3 MR-MTL vs λ | `mrmtl_lambda` | `scripts\figures.py` | `results/mrmtl_lambda.csv` |
| Table 4 200-round reference | — | `scripts\aggregate.py` | `results/summary_converged.csv` |
| Table 5 main results, paired CIs | `results/tables/main_results.tex` | `scripts\aggregate.py` | `results/summary_table.csv`, `paired_eps0.csv` |
| Table 6 Adult | `results/tables/adult_group_fairness.tex` | `scripts\aggregate.py` | `results/summary_table.csv`, `summary_converged.csv` |
| Table 7 robustness checks | — | `scripts\aggregate.py` | `results/summary_aux.csv`, `lr_check.csv` |
| Table 8 recommendations | `results/tables/recommended.tex` | `scripts\aggregate.py` | `results/recommended.csv` |
| §4.8 communication and compute cost | `results/tables/cost.tex` | `scripts\aggregate.py` | `results/summary_table.csv` |
| FedPer + q-FFL explanation (§4.5) | — | `scripts\diag_fedper_qffl.py` | `results/diag_fedper_qffl.csv` |

Figures are written to `paper/figures/` as PDF and PNG. Run counts, budget checks and GPU hours of the course
paper's runs: `results/sanity.txt`.

## Design in one paragraph
CIFAR-10 (60k images) is split over 20 clients with a label Dirichlet(α = 0.3) partition (the journal version also
checks six more partition draws and a map over α and the number of clients); ACSIncome 2018 has one client per state
(50 states and DC); UCI Adult (course paper) is split by occupation (one client per occupation with ≥ 500 rows). Each
client splits its data 70/10/20 (train/val/test). Every client trains with per-example DP-SGD (per-record gradients
clipped to norm 1, Gaussian noise, Poisson sampling rate 0.03). All clients take part in every round, and the noise
multiplier is calibrated per run from the exact number of private queries (gradient steps plus noised loss reports
for q-FFL and IFCA), so every configuration spends the same (ε, δ), with δ = 10⁻⁵ on CIFAR-10 and Adult and 10⁻⁶ on
ACSIncome. Fine-tuning branches from the FedAvg run so that both use the same number of steps. The CIFAR-10 model is
a small GroupNorm CNN (~0.14 M parameters), because BatchNorm would break per-example DP; the tabular data use an MLP.

## Live demo
`demo/` — Flower deployment (1 SuperLink + 3 SuperNodes talking HTTP on localhost) running DP FedPer for 5 rounds.
See `demo/README.md`.

## Layout
`pfl/` library · `configs/` · `scripts/` · `tests/` · `demo/` · `paper/` (course paper: figures + `refs.bib`) ·
`paper_journal/` (journal version, LaTeX) · `results/runs/` (one JSON per run) · `results/journal_facts.txt`
(every number of the journal version)

## Licence
Code: MIT. CIFAR-10: free research use with citation (Krizhevsky, 2009). Adult: UCI ML Repository, CC BY 4.0.
ACSIncome: OpenML data set 43136 (Ding et al., 2021, from the US Census ACS PUMS), CC0.
