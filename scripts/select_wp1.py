"""WP1 stage 1: choose each mechanism's settings on validation data (CIFAR-10, seed 0, eps0, main partition).

Candidates are seed-0 runs that keep the step budget R*S of the main protocol and change only the synchronisation
interval (R, S), the learning rate, the fine-tuning share, Per-FedAvg's meta-steps, IFCA's k or MR-MTL's lambda.
The score is the mean validation accuracy over clients of the model the mechanism deploys:
  - `summary_val` of the view (recorded for every view since 24 Nov 2026), otherwise
  - the last point of the training curve, but only for views whose deployed model is the one the curve tracks
    (fedavg, local, fedper, ifca, mrmtl). Fine-tuning and Per-FedAvg runs without `summary_val` get no score.
Reruns of one configuration are averaged. The pick is the highest validation score per mechanism; test accuracy
is listed for reference only and plays no part in the choice. Picks that differ from the main protocol need the
5-seed runs of WP1 stage 2.

  .venv\\Scripts\\python scripts\\select_wp1.py      # -> results/wp1_selection.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from _common import QUEUE_YAML, RESULTS, RUNS
from aggregate import defaults, eps_value, mrmtl_choice

CURVE_TRACKS = {"fedavg", "local", "fedper", "ifca", "mrmtl"}
METHODS = {"fedavg", "local", "perfedavg", "ifca", "fedper", "mrmtl"}
DATASET, SEED = "cifar10", 0


def candidate_rows(eps0: float) -> list[dict]:
    d = defaults(DATASET)
    budget = int(d["rounds"]) * int(d["local_steps"])
    rows = []
    for path in sorted(RUNS.glob(f"{DATASET}__*.json")):
        if path.name.endswith(".error.json"):
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        cfg = r["config"]
        if (cfg["method"] not in METHODS or cfg["aggregation"] != "mean" or int(cfg["seed"]) != SEED
                or eps_value(r["privacy"]["epsilon_target"]) != eps0
                or float(cfg["dirichlet_alpha"]) != float(d["dirichlet_alpha"])
                or int(cfg["num_clients"]) != int(d["num_clients"])
                or int(cfg["partition_seed"]) != int(d["partition_seed"])
                or cfg.get("clip_only") or cfg.get("shadow_seed") is not None or cfg.get("clip_diag")
                or float(cfg["delta"]) != float(d["delta"])
                or float(cfg["sample_rate"]) != float(d["sample_rate"])
                or float(cfg["clip_norm"]) != float(d["clip_norm"])
                or int(cfg["rounds"]) * int(cfg["local_steps"]) != budget):
            continue
        R, S = int(cfg["rounds"]), int(cfg["local_steps"])
        for view, v in r["views"].items():
            if "summary_val" in v:
                val, val_w, src = v["summary_val"]["mean"], v["summary_val"]["worst10"], "view"
            elif view in CURVE_TRACKS and r["curves"]["val_mean"]:
                val, val_w, src = r["curves"]["val_mean"][-1], r["curves"]["val_worst10"][-1], "curve"
            else:
                val, val_w, src = np.nan, np.nan, "none"
            pfa = cfg["method"] == "perfedavg"
            ms = cfg.get("perfedavg_meta_steps") or (S // 2) if pfa else np.nan
            rows.append({
                "view": view, "R": R, "S": S, "lr": float(cfg["lr_local"]),
                "ft": float(cfg["ft_fraction"]) if view == "finetune" else np.nan,
                "ms": ms,
                "pa": float(cfg["perfedavg_alpha"]) if pfa else np.nan,
                "pb": float(cfg["perfedavg_beta"]) if pfa else np.nan,
                "k": int(cfg["ifca_k"]) if cfg["method"] == "ifca" else np.nan,
                "lam": float(cfg["mrmtl_lambda"]) if cfg["method"] == "mrmtl" else np.nan,
                "val_mean": val, "val_worst10": val_w, "val_source": src,
                "test_mean": v["summary"]["mean"], "test_worst10": v["summary"]["worst10"],
                "run_id": r.get("run_id", path.stem),
            })
    return rows


def main():
    eps0 = float(yaml.safe_load(QUEUE_YAML.read_text(encoding="utf-8")).get("eps0", 2.0))
    df = pd.DataFrame(candidate_rows(eps0))
    if df.empty:
        print("no candidate runs")
        return
    d = defaults(DATASET)
    lam0 = mrmtl_choice(DATASET, float(d["dirichlet_alpha"]), eps0)
    keys = ["view", "R", "S", "lr", "ft", "ms", "pa", "pb", "k", "lam"]
    scored = df[df.val_source != "none"]
    agg = (scored.groupby(keys, dropna=False)
           .agg(val_mean=("val_mean", "mean"), val_worst10=("val_worst10", "mean"),
                test_mean=("test_mean", "mean"), test_worst10=("test_worst10", "mean"),
                n_runs=("run_id", "count"), val_source=("val_source", lambda s: "/".join(sorted(set(s)))),
                run_ids=("run_id", lambda s: " ".join(s)))
           .reset_index())
    main_ = ((agg.R == int(d["rounds"])) & (agg.S == int(d["local_steps"])) & (agg.lr == float(d["lr_local"]))
             & (agg.ft.isna() | (agg.ft == float(d["ft_fraction"])))
             & (agg.ms.isna() | (agg.ms == int(d["local_steps"]) // 2))
             & (agg.pa.isna() | (agg.pa == float(d["perfedavg_alpha"])))
             & (agg.pb.isna() | (agg.pb == float(d["perfedavg_beta"])))
             & (agg.k.isna() | (agg.k == int(d["ifca_k"])))
             & (agg.lam.isna() | (agg.lam == (lam0 if lam0 is not None else np.nan))))
    agg["main_protocol"] = main_
    agg["picked"] = False
    for view, g in agg.groupby("view"):
        agg.loc[g.val_mean.idxmax(), "picked"] = True
    agg = agg.sort_values(["view", "val_mean"], ascending=[True, False])
    agg.to_csv(RESULTS / "wp1_selection.csv", index=False)

    unscored = df[df.val_source == "none"]
    for view, g in agg.groupby("view", sort=True):
        print(f"\n{view}  ({len(g)} candidates)")
        for _, x in g.iterrows():
            cfg = f"R{x.R}-S{x.S} lr{x.lr:g}" + "".join(
                f" {n}{x[n]:g}" for n in ("ft", "ms", "pa", "pb", "k", "lam") if not pd.isna(x[n]))
            flag = ("PICK " if x.picked else "     ") + ("main" if x.main_protocol else "    ")
            print(f"  {flag}  {cfg:<28} val {x.val_mean:.3f}/{x.val_worst10:.3f}  "
                  f"test {x.test_mean:.3f}/{x.test_worst10:.3f}  n={x.n_runs} ({x.val_source})")
    if len(unscored):
        print(f"\n{len(set(unscored.run_id))} older runs carry no validation score for fine-tuning or Per-FedAvg "
              "(their configurations were rerun in Q38)")
    change = agg[agg.picked & ~agg.main_protocol]
    print("\nstage 2 (5 seeds) needed for:", ", ".join(
        f"{x.view}: R{x.R}-S{x.S} lr{x.lr:g}" + "".join(f" {n}{x[n]:g}" for n in ("ft", "ms", "pa", "pb", "k", "lam")
                                                        if not pd.isna(x[n]))
        for _, x in change.iterrows()) or "none")
    print("wrote", RESULTS / "wp1_selection.csv")


if __name__ == "__main__":
    main()
