"""LiRA membership-inference audit (Carlini et al., S&P 2022) over shadow runs.

A group of runs that differ only in `shadow_seed` (queue: shadow_seed 0..N-1) trains every client on a random half of
its train+test records. Each run's per-record scores are in results/lira/<run_id>.npz (written by the sweep). Every
run serves once as the target and the other runs as its shadows (leave-one-out, online LiRA with global variances,
the variant recommended for few shadows). Test accuracy is not involved.

  .venv\\Scripts\\python scripts\\lira.py      # -> results/lira.csv

Columns: AUC and true-positive rate at 1% and 0.1% false-positive rate, pooled over all clients' records, mean and
SD over targets; `auc_conf` is the plain confidence-threshold attack on the same records for comparison.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from _common import RESULTS


def tpr_at(labels, scores, fpr_target):
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(np.interp(fpr_target, fpr, tpr))


def audit(runs: list[dict], view: str):
    """runs: loaded npz dicts of one group. Returns per-target metrics (LiRA and confidence threshold)."""
    n_clients = sum(1 for k in runs[0] if k.startswith("in_"))
    out = []
    for t in range(len(runs)):
        others = [r for j, r in enumerate(runs) if j != t]
        lab, lira, conf = [], [], []
        for i in range(n_clients):
            IN = np.stack([r[f"in_{i}"] for r in others])                  # [shadows, records]
            PHI = np.stack([r[f"phi_{view}_{i}"] for r in others]).astype(np.float64)
            n_in, n_out = IN.sum(0), (~IN).sum(0)
            ok = (n_in > 0) & (n_out > 0)
            mu_in = np.where(ok, (PHI * IN).sum(0) / np.maximum(n_in, 1), 0.0)
            mu_out = np.where(ok, (PHI * ~IN).sum(0) / np.maximum(n_out, 1), 0.0)
            res_in = (PHI - mu_in)[IN & ok]
            res_out = (PHI - mu_out)[~IN & ok]
            s_in, s_out = max(res_in.std(), 1e-6), max(res_out.std(), 1e-6)
            phi_t, in_t = runs[t][f"phi_{view}_{i}"].astype(np.float64)[ok], runs[t][f"in_{i}"][ok]
            score = (-0.5 * ((phi_t - mu_in[ok]) / s_in) ** 2 - np.log(s_in)) - \
                    (-0.5 * ((phi_t - mu_out[ok]) / s_out) ** 2 - np.log(s_out))
            lab.append(in_t); lira.append(score); conf.append(phi_t)
        lab, lira, conf = np.concatenate(lab), np.concatenate(lira), np.concatenate(conf)
        out.append({"auc": roc_auc_score(lab, lira), "tpr_1pct": tpr_at(lab, lira, 0.01),
                    "tpr_01pct": tpr_at(lab, lira, 0.001), "auc_conf": roc_auc_score(lab, conf),
                    "n_records": int(len(lab))})
    return out


def main():
    files = sorted((RESULTS / "lira").glob("*.npz"))
    groups = defaultdict(list)
    for f in files:
        key = re.sub(r"-sh\d+", "", f.stem)
        key = re.sub(r"__s\d+$", "", key)
        groups[key].append(f)
    rows = []
    for key, fs in sorted(groups.items()):
        if len(fs) < 3:
            print(f"skip {key}: {len(fs)} runs (need >= 3)")
            continue
        runs = [dict(np.load(f)) for f in fs]
        views = sorted({k.split("_", 1)[1].rsplit("_", 1)[0] for k in runs[0] if k.startswith("phi_")})
        for view in views:
            per = pd.DataFrame(audit(runs, view))
            rows.append({"group": key, "view": view, "n_runs": len(fs),
                         **{f"{c}_mean": per[c].mean() for c in ("auc", "tpr_1pct", "tpr_01pct", "auc_conf")},
                         **{f"{c}_sd": per[c].std() for c in ("auc", "tpr_1pct", "tpr_01pct")},
                         "records_per_target": int(per.n_records.mean())})
            r = rows[-1]
            print(f"{key:<40} {view:<10} n={len(fs):>2} AUC {r['auc_mean']:.3f}  TPR@1% {r['tpr_1pct_mean']:.3f}  "
                  f"TPR@0.1% {r['tpr_01pct_mean']:.4f}  (confidence AUC {r['auc_conf_mean']:.3f})")
    if rows:
        pd.DataFrame(rows).to_csv(RESULTS / "lira.csv", index=False)
        print("wrote lira.csv")


if __name__ == "__main__":
    main()
