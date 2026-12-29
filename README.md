<div align="center">

<h1>Personalised Federated Learning<br>under Differential Privacy</h1>

**Does personalisation still pay off when every client trains with differential privacy?**

Five personalised federated learning methods and two baselines, compared under record-level DP-SGD on CIFAR-10,
ACSIncome (51 US states) and UCI Adult, for the average client and for the weakest 10%.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Opacus 1.6](https://img.shields.io/badge/Opacus-1.6-6E44FF)](https://opacus.ai/)
[![Flower 1.41](https://img.shields.io/badge/Flower-1.41-F2B705)](https://flower.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-3DA639)](LICENSE)

[**Journal draft (PDF)**](paper_journal/main.pdf) · [Key results](#key-results) ·
[How it is kept fair](#how-the-comparison-is-kept-fair) · [Reproduce](#reproduce-the-results) ·
[Flower demo](demo/README.md)

</div>

<p align="center">
  <img src="docs/images/overview.png" width="880" alt="Overview of the setup: each client trains with DP-SGD on its own data, the server aggregates the shared parameters and accounts for privacy, and every method is scored on utility, fairness, privacy and cost">
</p>

## Why this project

Hospitals, banks and public agencies often want to train a model together without pooling their records.
**Federated learning** keeps every record with its owner, and **differential privacy (DP)** limits how much the
trained models can reveal about any single record. DP costs accuracy, and it hurts some clients much more than
others. **Personalised** federated learning, where each client ends up with its own model, is often proposed to
win that accuracy back.

This project tests that claim under a fair protocol. Every method uses the same data split, model, privacy
accountant and budget (ε, δ). Every private query is counted. And every method, including the baseline where each
client simply trains alone, is tuned on validation data.

**7** mechanisms · **3** datasets · **1,429** training runs · **148.9** GPU hours on one laptop GPU · **980** private runs, all within budget

## Key results

**CIFAR-10, 20 clients with strong label skew (Dirichlet α = 0.3), ε = 2, every method tuned on validation
data.** Mean ± SD over seeds; the difference to local-only training is paired by seed.

| Method | Mean acc. (%) | Worst-10% acc. (%) | Mean vs. local (pts) | Seeds |
|:--|--:|--:|--:|--:|
| **Local only** | 56.2 ± 0.4 | 38.0 ± 1.5 | — | 10 |
| FedPer | 56.2 ± 0.7 | 37.8 ± 1.4 | +0.0 | 10 |
| MR-MTL | 56.1 ± 0.4 | 38.0 ± 1.7 | −0.1 | 10 |
| Fine-tuning | 55.8 ± 0.4 | 38.1 ± 1.3 | −0.4 | 10 |
| IFCA | 53.6 ± 0.5 | 34.6 ± 1.4 | −2.6 | 5 |
| Per-FedAvg | 53.3 ± 1.2 | 35.0 ± 6.5 | −2.9 | 5 |
| DP-FedAvg (global model) | 37.8 ± 1.9 | 26.2 ± 3.3 | −18.3 | 5 |

That partition is one random draw. On seven draws, this one included (settings tuned on this draw, three seeds
each), FedPer is ahead of local-only training on every draw. Over the same draws MR-MTL ties local-only training
(+0.0) and fine-tuning trails it by 0.5 points of mean accuracy.

| FedPer minus local only, ε = 2 | Mean accuracy (pts) | Worst-10% of clients (pts) |
|:--|--:|--:|
| Main partition, 10 seeds | +0.0 (95% CI −0.4 to +0.4) | −0.2 (−1.9 to +1.5) |
| Seven partition draws | **+1.0** (+0.5 to +1.5) | **+1.9** (+0.8 to +3.0) |

**What else we found**

- **Comparisons at one shared setting mislead.** With one setting for every method (the course paper), every
  federated method scored below local-only training at ε = 2. Tuning raised the federated methods by up to 10.0
  points of mean accuracy, and local-only training by 0.2.
- **Re-tune at every budget.** On ACSIncome at ε = 0.5, learning rates carried over from ε = 2 spread the
  methods' worst-10% accuracy over 17.2 points; re-tuning shrinks the spread to 3.6.
- **The cost of DP is the noise, not the clipping.** At tuned learning rates the noise costs 6.9 to 10.6 points of
  mean accuracy and clipping at most 1.7 (CIFAR-10, ε = 2).
- **One global model needs near-balanced labels.** Under strong label skew DP-FedAvg is 18.3 points behind
  local-only training. With near-balanced labels (α = 10) it is ahead by 3.0 to 9.0 points at ε = 2, for 10 to 80
  clients (untuned settings, one seed). On ACSIncome's large state silos, DP at ε = 2 costs every method at most
  0.6 points of mean accuracy.
- **No measurable membership leakage at ε ≤ 8.** A likelihood-ratio attack (LiRA) reaches an AUC of 0.500 to 0.502
  against every private model, and 0.806 against non-private local models trained five times longer, so the attack
  itself has power.

### When does federation pay?

<p align="center">
  <img src="paper_journal/figures/wp3_map.png" width="640" alt="Heatmaps of mechanism minus local-only accuracy for FedPer, fine-tuning and a global model, by label skew and number of clients, without DP and at epsilon 2 and 0.5">
</p>

<sub>Mechanism minus local-only training (mean client accuracy, points) by label skew α (lower = stronger skew) and
number of clients K, without DP and at ε = 2 and 0.5. Rows: FedPer, fine-tuning and one global model (DP-FedAvg;
FedAvg without DP). Green: the federated mechanism is ahead. Untuned main-protocol settings, seed 0. Grey: no
partition with at least 300 records per client.</sub>

## Methods compared

| Method | What each client ends up with | Shared with the server |
|:--|:--|:--|
| Local only (baseline) | its own model, trained alone | nothing |
| DP-FedAvg (baseline) | one global model for everyone | the whole model |
| Fine-tuning | the global model, then more private steps on its own data | the whole model |
| FedPer | a shared body with its own head | the body |
| MR-MTL | its own model, pulled towards the mean of all clients' models | the whole model |
| IFCA | the cluster model with the lowest (noisy) loss | updates to one of *m* cluster models |
| Per-FedAvg | a meta-learned model, adapted with a few private steps | the whole model |

## How the comparison is kept fair

- **Same budget for every method.** One Rényi-DP accountant counts every private query: gradient steps, IFCA's
  loss reports, Per-FedAvg's two queries per meta-step and its test-time adaptation. The noise multiplier σ is
  calibrated for each run, so a method that asks more queries pays with more noise, and every method spends the
  same (ε, δ). All 980 private runs end within budget.
- **Every method is tuned, the baseline included.** Each search axis (learning rate, synchronisation interval,
  fine-tuning share, number of clusters, λ, meta-steps and step sizes) is extended until the pick is interior or
  the method has turned into local-only training, and the learning rate is re-tuned at each budget.
- **Paired statistics.** Differences are paired by seed, with 95% confidence intervals and a Holm correction over
  18 comparisons; per-client intervals show which clients gain and which lose.
- **More than one draw.** The main CIFAR-10 result is checked on seven partition draws and on a map over label
  skew and the number of clients.

### What is measured

| Group | Metrics |
|:--|:--|
| Utility | mean client accuracy; gain over the DP global model and over tuned local-only training |
| Fairness | worst-10% and worst-25% client accuracy, SD and variance across clients, Jain's index; demographic-parity and equal-opportunity gaps (Adult and ACSIncome, by sex) |
| Privacy | ε and δ (Opacus RDP accountant); LiRA membership inference (AUC, true-positive rate at 1% and 0.1% false-positive rate); loss-threshold attack (AUC / accuracy / advantage) |
| Cost | MB per round and total, seconds per round, peak GPU memory, DP time overhead |

## Engineering and reproducibility

- **Every number is traceable.** Each finished run writes one JSON file to `results/runs/` (1,429 files,
  committed), so every table and figure rebuilds without re-training. `scripts/journal_facts.py` recomputes every
  number in the journal draft into `results/journal_facts.txt`, and comments in the LaTeX source point to the
  section that holds each one.
- **Runs on a laptop.** All experiments ran on a 4 GB GTX 1650 through a resumable sweep runner that reads one
  queue file (`configs/queue.yaml`); every hyperparameter lives in `configs/base.yaml`.
- **Tested.** `tests/test_cpu.py` checks, on generated data and in about two minutes on a CPU, that every method
  runs with and without DP, the accountant hits the target ε, both per-example gradient backends agree and every
  client answers the same number of queries.
- **Pinned.** Exact versions are in `requirements-lock.txt` and `env.txt`.
- **Deployable.** A [Flower](https://flower.ai/) demo (one SuperLink and three SuperNodes talking HTTP on
  localhost) runs DP FedPer for five rounds; see [`demo/README.md`](demo/README.md).

## Quick start

Windows, PowerShell; tested on a GTX 1650 (4 GB). On Linux or macOS use `.venv/bin/python` and `/` paths.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .     # makes pfl importable (the Flower demo needs it)
.venv\Scripts\python tests\test_cpu.py       # ~2 min on a CPU, generated data, no download
.venv\Scripts\python scripts\run.py --method fedper --eps 2 --seed 0
```
The last line is one real run; it downloads CIFAR-10 on first use.

## Reproduce the results

### Data
`scripts\dataset_stats.py` downloads CIFAR-10 and UCI Adult. ACSIncome (2018, OpenML data set 43136) is one file:
```powershell
New-Item -ItemType Directory -Force data\acs | Out-Null
curl.exe -L -o data\acs\acsincome_2018.parquet https://data.openml.org/datasets/0004/43136/dataset_43136.pq
Get-FileHash data\acs\acsincome_2018.parquet
```
The SHA256 should be `2B627B6D2B0A72138B76430C640353EFF2F32578E46CD96EF7E1B91CED688256`.

If the CIFAR-10 download fails with `CERTIFICATE_VERIFY_FAILED` (seen with Python's SSL store on Windows), fetch the
archive with the system `curl` instead; torchvision checks its md5 and extracts it on the next run:
`curl.exe -L -o data\cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`

### Experiments
```powershell
.venv\Scripts\python scripts\dataset_stats.py   # downloads CIFAR-10 + Adult; table + plot
.venv\Scripts\python scripts\smoke.py           # GPU, gradients, every method, accountant, timing
.venv\Scripts\python scripts\sweep.py           # all experiments in configs\queue.yaml (resumable)
.venv\Scripts\python scripts\status.py          # progress + ETA
```
One run: `.venv\Scripts\python scripts\run.py --method fedper --eps 2 --seed 0`

Hyperparameters live in one place: `configs/base.yaml`. The experiment list is `configs/queue.yaml`. Every finished
run writes one JSON file to `results\runs\` (committed), so all tables and figures can be rebuilt without re-running
the sweep.

### Journal version: numbers and figures
```powershell
.venv\Scripts\python scripts\aggregate.py        # summary CSVs (the sync figure needs them)
.venv\Scripts\python scripts\select_wp1.py       # -> results\wp1_selection.csv (tuned picks)
.venv\Scripts\python scripts\wp3_map.py          # -> results\wp3_map.csv (skew x clients map)
.venv\Scripts\python scripts\lira.py             # -> results\lira.csv (LiRA audit)
.venv\Scripts\python scripts\journal_facts.py    # -> results\journal_facts.txt (every number)
.venv\Scripts\python scripts\journal_figures.py  # -> paper_journal\figures (main-text figures)
.venv\Scripts\python scripts\overview.py         # -> docs\images\overview.png (README diagram)
```
`lira.py` needs the per-record attack scores in `results\lira\*.npz` (33 MB, written by the sweep, not in the repo);
its output `results\lira.csv` is committed. Comments in the LaTeX source (`% facts ...`) point to the section of
`journal_facts.txt` that holds each number. The appendix figures come from `scripts\figures.py` (`paper\figures`).

<details>
<summary><b>Course paper: figures and tables</b></summary>

```powershell
.venv\Scripts\python scripts\aggregate.py       # results\summary_*.csv, recommended.csv, sanity.txt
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

</details>

## Design details

CIFAR-10 (60k images) is split over 20 clients with a label Dirichlet(α = 0.3) partition (the journal version also
checks six more partition draws and a map over α and the number of clients); ACSIncome 2018 has one client per state
(50 states and DC); UCI Adult (course paper) is split by occupation (one client per occupation with ≥ 500 rows). Each
client splits its data 70/10/20 (train/val/test). Every client trains with per-example DP-SGD (per-record gradients
clipped to norm 1, Gaussian noise, Poisson sampling rate 0.03). All clients take part in every round, and the noise
multiplier is calibrated per run from the exact number of private queries (gradient steps plus noised loss reports
for q-FFL and IFCA), so every configuration spends the same (ε, δ), with δ = 10⁻⁵ on CIFAR-10 and Adult and 10⁻⁶ on
ACSIncome. Fine-tuning branches from the FedAvg run so that both use the same number of steps. The CIFAR-10 model is
a small GroupNorm CNN (~0.14 M parameters), because BatchNorm would break per-example DP; the tabular data use an MLP.

## Repository layout

```
pfl/            library: data, models, DP-SGD + accountant, the seven methods, metrics
configs/        base.yaml (every hyperparameter) · queue.yaml (every experiment)
scripts/        run.py · sweep.py · aggregate.py · lira.py · journal_facts.py · figures
results/        runs/ (one JSON per run) · journal_facts.txt (every number in the paper)
tests/          CPU tests on generated data
demo/           Flower deployment demo
paper_journal/  journal draft: LaTeX source, figures, PDF
paper/          course paper: figures and refs.bib
docs/images/    README figures
```

## Papers

- **Journal version (in preparation):** [`paper_journal/`](paper_journal/) holds the LaTeX source and the current
  [draft PDF](paper_journal/main.pdf). Every method, and the local-only baseline, is tuned on validation data, the
  learning rate is re-tuned at each privacy budget, and it adds ACSIncome (51 US states), more partition draws and a
  likelihood-ratio membership-inference audit (LiRA).
- **Course paper (October 2026):** *"A Controlled Comparison of Personalisation Mechanisms for Fairness in
  Differentially Private Federated Learning"*. It uses one setting for every mechanism (the "main protocol") and
  also tests the q-FFL fairness objective. The manuscript is a Word file and is not in the repo; its figures and
  `refs.bib` are in [`paper/`](paper/).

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

## Authors

Chaitanya Patil, Aprark, Tanishq Jain and Dr. Kalaavathi B (VIT Vellore).

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). CIFAR-10: free research use with citation (Krizhevsky, 2009). Adult: UCI ML
Repository, CC BY 4.0. ACSIncome: OpenML data set 43136 (Ding et al., 2021, from the US Census ACS PUMS), CC0.
