"""WP3: when does federation pay? Accuracy of local-only training, FedAvg + fine-tuning and FedPer over label skew
(Dirichlet alpha) x number of clients K, CIFAR-10, main protocol otherwise, seed 0 (blocks Q39-Q42; the main
protocol is alpha 0.3, K 20, partition_seed 42; Q40 adds partition_seed 43 and 44).

  .venv\\Scripts\\python scripts\\wp3_map.py       # -> results/wp3_map.csv, prints the grids

Columns: mean and worst-10% client accuracy per mechanism, and each mechanism minus local-only training
(points; positive = federation pays). One seed per cell, so read single cells with care; the partition draws
show how much the base cell moves with the partition alone.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import RESULTS, RUNS
from aggregate import defaults, eps_value

VIEWS = {"local": "local", "finetune": "fedavg", "fedper": "fedper", "fedavg": "fedavg"}  # view -> method


def load() -> pd.DataFrame:
    d = defaults("cifar10")
    same = ("rounds", "local_steps", "lr_local", "sample_rate", "clip_norm", "ft_fraction", "aggregation")
    rows = []
    for path in sorted(RUNS.glob("cifar10__*.json")):
        if path.name.endswith(".error.json"):
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        c = r["config"]
        if (c["method"] not in ("local", "fedavg", "fedper") or int(c["seed"]) != 0 or c.get("clip_only")
                or c.get("shadow_seed") is not None or c.get("tag") or any(c[k] != d[k] for k in same)):
            continue
        for view, v in r["views"].items():
            if view not in VIEWS:
                continue
            rows.append({"alpha": float(c["dirichlet_alpha"]), "K": int(c["num_clients"]),
                         "partition_seed": int(c["partition_seed"]),
                         "eps": eps_value(r["privacy"]["epsilon_target"]), "view": view,
                         "mean": v["summary"]["mean"], "worst10": v["summary"]["worst10"]})
    return pd.DataFrame(rows)


def main():
    df = load()
    keys = ["eps", "alpha", "K", "partition_seed"]
    wide = df.pivot_table(index=keys, columns="view", values=["mean", "worst10"]).reset_index()
    wide.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in wide.columns]
    for v in ("finetune", "fedper", "fedavg"):
        for m in ("mean", "worst10"):
            if f"{m}_{v}" in wide and f"{m}_local" in wide:
                wide[f"{m}_{v}_minus_local"] = 100 * (wide[f"{m}_{v}"] - wide[f"{m}_local"])
    wide = wide.sort_values(keys, ascending=[False, True, True, True])
    wide.to_csv(RESULTS / "wp3_map.csv", index=False)
    base = wide.partition_seed == int(defaults("cifar10")["partition_seed"])
    for eps, g in wide[base].groupby("eps", sort=False):
        for v in ("fedper", "finetune"):
            col = f"mean_{v}_minus_local"
            if col not in g:
                continue
            grid = g.pivot_table(index="alpha", columns="K", values=col)
            print(f"\neps {eps:g}: {v} minus local, mean accuracy (points; rows alpha, columns K)")
            print(grid.round(1).to_string(na_rep="  -"))
    pd_ = wide[(wide.alpha == float(defaults("cifar10")["dirichlet_alpha"]))
               & (wide.K == int(defaults("cifar10")["num_clients"]))]
    if len(pd_):
        print("\nbase cell by partition draw (points):")
        print(pd_[["eps", "partition_seed", "mean_local", "mean_fedper_minus_local",
                   "mean_finetune_minus_local"]].round(3).to_string(index=False))
    print("wrote", RESULTS / "wp3_map.csv")


if __name__ == "__main__":
    main()
