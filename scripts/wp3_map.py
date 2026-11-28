"""WP3: when does federation pay? Accuracy of local-only training, FedAvg + fine-tuning and FedPer over label skew
(Dirichlet alpha) x number of clients K, CIFAR-10, main protocol otherwise, seed 0 (blocks Q39-Q42; the main
protocol is alpha 0.3, K 20, partition_seed 42; Q40 adds partition_seed 43 and 44).

  .venv\\Scripts\\python scripts\\wp3_map.py       # -> results/wp3_map.csv, prints the grids

Columns: mean and worst-10% client accuracy per mechanism, and each mechanism minus local-only training
(points; positive = federation pays). One seed per cell, so read single cells with care; the partition draws
show how much the base cell moves with the partition alone. Column `setting`: main protocol, or each
mechanism's WP1 tuned settings (Q44: alpha 0.3 x K10/K20/K40 at eps0 and 0.5; worst-10% grids printed for these).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import RESULTS, RUNS
from aggregate import defaults, eps_value

VIEWS = {"local": "local", "finetune": "fedavg", "fedper": "fedper", "fedavg": "fedavg"}  # view -> method


# WP1 tuned settings (scripts/select_wp1.py, 26 Nov; queue block Q44): method -> (overrides, views it supplies)
TUNED = {
    "local": ({"lr_local": 0.1}, ("local",)),
    "fedper": ({"rounds": 160, "local_steps": 5, "lr_local": 0.1}, ("fedper",)),
    "fedavg": ({"rounds": 800, "local_steps": 1, "ft_fraction": 0.5}, ("finetune",)),
}
SAME = ("rounds", "local_steps", "lr_local", "sample_rate", "clip_norm", "ft_fraction", "aggregation")


def setting_of(c: dict, d: dict) -> str | None:
    """'main' if the run uses the main protocol, 'tuned' if it uses its method's WP1 pick, else None."""
    if all(c[k] == d[k] for k in SAME):
        return "main"
    over = TUNED[c["method"]][0]
    if all(c[k] == over.get(k, d[k]) for k in SAME):
        return "tuned"
    return None


def load() -> pd.DataFrame:
    d = defaults("cifar10")
    rows = []
    for path in sorted(RUNS.glob("cifar10__*.json")):
        if path.name.endswith(".error.json"):
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        c = r["config"]
        if (c["method"] not in ("local", "fedavg", "fedper") or int(c["seed"]) != 0 or c.get("clip_only")
                or c.get("shadow_seed") is not None or c.get("tag")):
            continue
        setting = setting_of(c, d)
        if setting is None:
            continue
        for view, v in r["views"].items():
            if view not in VIEWS or (setting == "tuned" and view not in TUNED[c["method"]][1]):
                continue
            rows.append({"setting": setting, "alpha": float(c["dirichlet_alpha"]), "K": int(c["num_clients"]),
                         "partition_seed": int(c["partition_seed"]),
                         "eps": eps_value(r["privacy"]["epsilon_target"]), "view": view,
                         "mean": v["summary"]["mean"], "worst10": v["summary"]["worst10"]})
    return pd.DataFrame(rows)


def main():
    df = load()
    keys = ["setting", "eps", "alpha", "K", "partition_seed"]
    wide = df.pivot_table(index=keys, columns="view", values=["mean", "worst10"]).reset_index()
    wide.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in wide.columns]
    for v in ("finetune", "fedper", "fedavg"):
        for m in ("mean", "worst10"):
            if f"{m}_{v}" in wide and f"{m}_local" in wide:
                wide[f"{m}_{v}_minus_local"] = 100 * (wide[f"{m}_{v}"] - wide[f"{m}_local"])
    wide = wide.sort_values(keys, ascending=[True, False, True, True, True])
    wide.to_csv(RESULTS / "wp3_map.csv", index=False)
    base = wide.partition_seed == int(defaults("cifar10")["partition_seed"])
    for (setting, eps), g in wide[base].groupby(["setting", "eps"], sort=False):
        for v in ("fedper", "finetune"):
            for m in ("mean", "worst10"):
                col = f"{m}_{v}_minus_local"
                if col not in g or g[col].isna().all() or (m == "worst10" and setting == "main"):
                    continue
                grid = g.pivot_table(index="alpha", columns="K", values=col)
                print(f"\n[{setting}] eps {eps:g}: {v} minus local, {m} accuracy (points; rows alpha, columns K)")
                print(grid.round(1).to_string(na_rep="  -"))
    pd_ = wide[(wide.setting == "main") & (wide.alpha == float(defaults("cifar10")["dirichlet_alpha"]))
               & (wide.K == int(defaults("cifar10")["num_clients"]))]
    if len(pd_):
        print("\nbase cell by partition draw (points):")
        print(pd_[["eps", "partition_seed", "mean_local", "mean_fedper_minus_local",
                   "mean_finetune_minus_local"]].round(3).to_string(index=False))
    print("wrote", RESULTS / "wp3_map.csv")


if __name__ == "__main__":
    main()
