"""Figures for the journal version (level 3): paper_journal/figures/*.pdf (vector) + *.png (300 dpi).

  .venv\\Scripts\\python scripts\\journal_figures.py      # run scripts\\journal_facts.py first

who_gains_eps2: per-client gain over local-only training at eps 2 (CIFAR-10) against client size, one panel per
mechanism (results/who_gains_eps2.csv, written by journal_facts.py sections J and K). Error bars are t-based 95%
CIs over seeds; a filled marker means the CI excludes zero. Style, colours and markers come from figures.py, so
each mechanism keeps its colour across the paper. Identity is carried by the panel titles and marker shapes, not
by colour (FedPer's green and fine-tuning's orange are hard to tell apart for protan readers).

wp3_map: mechanism minus local-only training over label skew x number of clients (figures.fig_wp3_map), with the
global model (FedAvg / DP-FedAvg at the main settings) as a third row.

sync_frequency: accuracy against local steps per round S at eps 2, clipping only and no DP (figures.fig_sync; reads
results/summary_aux.csv and summary_table.csv from aggregate.py). The appendix figures come from figures.py
(paper/figures).
"""
from __future__ import annotations

import os

from _common import RESULTS, ROOT

os.environ.setdefault("PFL_PAPER_OUT", str(ROOT / "paper_journal"))
import figures as F  # noqa: E402  (rcParams, palette; F.FIG = paper_journal/figures)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PANELS = (  # (family in who_gains_eps2.csv, view, title)
    ("final", "fedper", "FedPer (S = 1, η = 0.2)"),
    ("final", "finetune", "Fine-tuning (75% of steps, η = 0.1)"),
    ("final", "mrmtl", "MR-MTL (λ = 0.001, η = 0.1)"),
    ("24nov", "fedper", "FedPer, earlier pick (S = 5, η = 0.1)"),
)


def fig_who_gains():
    w = pd.read_csv(RESULTS / "who_gains_eps2.csv")
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.6), sharex=True, sharey=True)
    for ax, (fam, view, title) in zip(axes.flat, PANELS):
        g = w[(w.family == fam) & (w.view == view)].sort_values("n_train")
        if g.empty:
            ax.set_visible(False)
            continue
        _, color, marker = F.STYLE[view]
        ax.axhline(0, color=F.INK2, linewidth=1.0, linestyle=(0, (6, 4)), zorder=1)
        ax.errorbar(g.n_train, g.gain, yerr=[g.gain - g.gain_lo, g.gain_hi - g.gain], fmt="none", ecolor=color,
                    elinewidth=0.9, capsize=0, zorder=2)
        sig = g.ci_sign != 0  # from the unrounded CI (journal_facts.py)
        ax.scatter(g.n_train[sig], g.gain[sig], marker=marker, s=42, facecolor=color, edgecolor=color,
                   linewidth=0.6, zorder=3)
        ax.scatter(g.n_train[~sig], g.gain[~sig], marker=marker, s=42, facecolor="white", edgecolor=color,
                   linewidth=1.0, zorder=3)
        weak = g[g.weakest]  # ring the client that is weakest under local-only training
        ax.scatter(weak.n_train, weak.gain, marker="o", s=190, facecolor="none", edgecolor=F.INK, linewidth=0.9,
                   zorder=4)
        up, down = int((g.ci_sign > 0).sum()), int((g.ci_sign < 0).sum())
        ax.set_title(f"{title}\n{int(g.n_seeds.iloc[0])} seeds; {up} clients gain, {down} lose (95% CI)", loc="left")
    for ax in axes[1]:
        ax.set_xlabel("Training records per client")
    for ax in axes[:, 0]:
        ax.set_ylabel("Gain over local only (pts)")
    axes[0, 0].set_xlim(300, 4100)
    key = [plt.Line2D([], [], color=F.INK2, marker="o", linestyle="none", markersize=5, label="CI excludes 0"),
           plt.Line2D([], [], color=F.INK2, marker="o", markerfacecolor="white", linestyle="none", markersize=5,
                      label="CI includes 0"),
           plt.Line2D([], [], color=F.INK, marker="o", markerfacecolor="none", linestyle="none", markersize=10,
                      markeredgewidth=0.9, label="weakest client under local only")]
    axes[1, 0].legend(handles=key, loc="lower right", frameon=False, handletextpad=0.4, borderaxespad=0.2)
    F.save(fig, "who_gains_eps2")


def main():
    fig_who_gains()
    # WP3 map with the global model as a third row (results/wp3_map.csv; journal_facts.py sections E and P)
    F.fig_wp3_map(views=(("fedper", "FedPer"), ("finetune", "Fine-tuning"), ("fedavg", "Global model")))
    # Accuracy against the synchronisation interval S (Section 4.4)
    F.fig_sync(2.0)


if __name__ == "__main__":
    main()
