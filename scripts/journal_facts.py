"""Numbers for the journal version's new Results subsections (level 3, Nov 2026), read straight from
results/runs/*.json, results/lira.csv and results/wp3_map.csv. Every number in those subsections must appear here.

  .venv\\Scripts\\python scripts\\journal_facts.py      # -> results/journal_facts.txt

Accuracies in %, differences in percentage points. "a +- b" = mean +- SD over seeds; paired differences give the
mean over seeds with a t-based 95% CI and the number of seeds in which the difference is positive.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from _common import RESULTS, RUNS
from aggregate import defaults, mrmtl_choice

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}
OUT: list[str] = []


def say(*a):
    OUT.append(" ".join(str(x) for x in a))


def run(ds: str, label: str, eps: str, seed: int) -> dict | None:
    p = RUNS / f"{ds}__{label}__eps{eps}__s{seed}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def vals(ds, label, eps, view, seeds, key="mean", src="summary"):
    out = {}
    for s in seeds:
        r = run(ds, label, eps, s)
        if r is not None and view in r["views"]:
            out[s] = 100 * r["views"][view][src][key]
    return out


def ms(d: dict) -> str:
    v = np.array(list(d.values()))
    if len(v) == 0:
        return "n/a"
    sd = f" +- {v.std(ddof=1):.1f}" if len(v) > 1 else ""
    return f"{v.mean():.1f}{sd} (n={len(v)})"


def paired(a: dict, b: dict) -> str:
    s = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in s])
    if len(d) < 2:
        return f"{d.mean():+.1f} (n={len(d)})" if len(d) else "n/a"
    h = T95[len(d) - 1] * d.std(ddof=1) / math.sqrt(len(d))
    return (f"{d.mean():+.1f} [95% CI {d.mean() - h:+.1f}, {d.mean() + h:+.1f}], "
            f"positive in {int((d > 0).sum())}/{len(d)} seeds, range {d.min():+.1f}..{d.max():+.1f}")


def jain(ds, label, eps, view, seeds):
    return {s: v / 100 for s, v in vals(ds, label, eps, view, seeds, "jain").items()}


def section_tuned():
    say("== A. CIFAR-10 at eps 2, main protocol vs WP1 tuned settings (5 seeds) ==")
    S5 = range(5)
    lam = mrmtl_choice("cifar10", float(defaults("cifar10")["dirichlet_alpha"]), 2.0)
    mr = f"mrmtl-lam{lam:g}"
    rows = [  # name, main (label, view), tuned (label, view), tuned setting
        ("DP-FedAvg", ("fedavg", "fedavg"), ("fedavg-R800-S1-lr0.2", "fedavg"), "R800 S1 lr0.2"),
        ("Fine-tuning", ("fedavg", "finetune"), ("fedavg-R800-S1-ft0.5", "finetune"), "R800 S1 ft0.5"),
        ("Local only", ("local", "local"), ("local-lr0.1", "local"), "lr0.1"),
        ("Per-FedAvg", ("perfedavg", "perfedavg"), ("perfedavg-ms20", "perfedavg"), "20 meta-steps"),
        ("IFCA", ("ifca", "ifca"), ("ifca-k5", "ifca"), "k=5"),
        ("FedPer", ("fedper", "fedper"), ("fedper-R160-S5-lr0.1", "fedper"), "R160 S5 lr0.1"),
        ("MR-MTL", (mr, "mrmtl"), (mr, "mrmtl"), f"lambda {lam:g} (unchanged)"),
    ]
    tuned = {}
    for name, (ml, mv), (tl, tv), setting in rows:
        m_mean, m_w = vals("cifar10", ml, "2", mv, S5), vals("cifar10", ml, "2", mv, S5, "worst10")
        t_mean, t_w = vals("cifar10", tl, "2", tv, S5), vals("cifar10", tl, "2", tv, S5, "worst10")
        t_sd = vals("cifar10", tl, "2", tv, S5, "std")
        tj = jain("cifar10", tl, "2", tv, S5)
        tuned[name] = (t_mean, t_w)
        say(f"{name:<12} tuned [{setting}]: mean {ms(t_mean)}, worst10 {ms(t_w)}, client SD {ms(t_sd)}, "
            f"Jain {np.mean(list(tj.values())):.3f} +- {np.std(list(tj.values()), ddof=1):.3f} | "
            f"main: mean {ms(m_mean)}, worst10 {ms(m_w)} | tuning gain mean {paired(t_mean, m_mean)}; "
            f"worst10 {paired(t_w, m_w)}")
    lm, lw = tuned["Local only"]
    say("-- paired against tuned local-only training --")
    for name in ("FedPer", "Fine-tuning", "MR-MTL", "Per-FedAvg", "IFCA", "DP-FedAvg"):
        m, w = tuned[name]
        say(f"{name:<12} minus local: mean {paired(m, lm)}; worst10 {paired(w, lw)}")
    dm, dw = tuned["DP-FedAvg"]
    say("-- gain over tuned DP-FedAvg (mean) --")
    for name in ("Local only", "MR-MTL", "FedPer", "Fine-tuning", "Per-FedAvg", "IFCA"):
        say(f"{name:<12} {paired(tuned[name][0], dm)}")


def section_sync():
    say("\n== B. Synchronisation sweep, CIFAR-10, R*S = 800 fixed, lr 0.05, seeds 0-2 ==")
    S3 = range(3)
    for method, views in (("fedavg", ("fedavg", "finetune")), ("fedper", ("fedper",))):
        for R, S in ((40, 20), (160, 5), (800, 1)):
            base = method if S == 20 else f"{method}-R{R}-S{S}"
            for view in views:
                dp = (vals("cifar10", base, "2", view, S3), vals("cifar10", base, "2", view, S3, "worst10"))
                cl = (vals("cifar10", f"{base}-clip", "inf", view, S3),
                      vals("cifar10", f"{base}-clip", "inf", view, S3, "worst10"))
                nd = (vals("cifar10", base, "inf", view, S3), vals("cifar10", base, "inf", view, S3, "worst10"))
                say(f"{view:<9} S={S:<2} R={R:<3} eps2 {ms(dp[0])} / {ms(dp[1])} | clip only {ms(cl[0])} / "
                    f"{ms(cl[1])} | no DP {ms(nd[0])} / {ms(nd[1])} | noise cost (clip - eps2) {paired(cl[0], dp[0])}"
                    f" | clipping cost (noDP - clip) {paired(nd[0], cl[0])}")
    lo = (vals("cifar10", "local", "2", "local", S3), vals("cifar10", "local", "2", "local", S3, "worst10"))
    lc = vals("cifar10", "local-clip", "inf", "local", S3)
    ln = vals("cifar10", "local", "inf", "local", S3)
    say(f"local     (no sync)  eps2 {ms(lo[0])} / {ms(lo[1])} | clip only {ms(lc)} | no DP {ms(ln)}")


def section_lira():
    say("\n== C. LiRA (online, leave-one-out, seed 0; n_runs = target models) ==")
    li = pd.read_csv(RESULTS / "lira.csv")
    for _, x in li.iterrows():
        say(f"{x.group:<28} {x.view:<9} n={x.n_runs:<2} AUC {x.auc_mean:.3f} +- {x.auc_sd:.3f}  "
            f"TPR@1%FPR {x.tpr_1pct_mean:.4f}  TPR@0.1%FPR {x.tpr_01pct_mean:.4f}")


def section_acs():
    say("\n== D. ACSIncome (51 states), seeds 0-2 ==")
    S3 = range(3)
    alpha = float(defaults("acsincome")["dirichlet_alpha"])
    for eps in ("inf", "8", "2", "0.5"):
        lam = mrmtl_choice("acsincome", alpha, float(eps) if eps != "inf" else math.inf)
        lab = {"DP-FedAvg": ("fedavg", "fedavg"), "Fine-tuning": ("fedavg", "finetune"), "Local only": ("local", "local"),
               "Per-FedAvg": ("perfedavg", "perfedavg"), "IFCA": ("ifca", "ifca"), "FedPer": ("fedper", "fedper")}
        if lam is not None:
            lab[f"MR-MTL (lam {lam:g})"] = (f"mrmtl-lam{lam:g}", "mrmtl")
        say(f"-- eps {eps} --")
        lm = vals("acsincome", "local", eps, "local", S3)
        lw = vals("acsincome", "local", eps, "local", S3, "worst10")
        for name, (l, v) in lab.items():
            m, w = vals("acsincome", l, eps, v, S3), vals("acsincome", l, eps, v, S3, "worst10")
            g = [run("acsincome", l, eps, s) for s in S3]
            dpg = [100 * r["views"][v]["group"]["pooled"]["dp_gap"] for r in g if r]
            eog = [100 * r["views"][v]["group"]["pooled"]["eo_gap"] for r in g if r]
            sig = [r["privacy"]["sigma"] for r in g if r and r["privacy"].get("sigma")]
            extra = f" sigma {np.mean(sig):.2f}" if sig else ""
            say(f"{name:<20} mean {ms(m)} worst10 {ms(w)} | minus local: mean {paired(m, lm)}; worst10 "
                f"{paired(w, lw)} | sex DP gap {np.mean(dpg):.1f} EO gap {np.mean(eog):.1f}{extra}")
    say("-- clipping only (Q45: C = 1, Poisson batches, no noise) against eps 2 and no DP --")
    clip = {"DP-FedAvg": ("fedavg", "fedavg"), "Fine-tuning": ("fedavg", "finetune"), "Local only": ("local", "local"),
            "Per-FedAvg": ("perfedavg", "perfedavg"), "IFCA": ("ifca", "ifca"), "FedPer": ("fedper", "fedper")}
    lc = vals("acsincome", "local-clip", "inf", "local", S3)
    lcw = vals("acsincome", "local-clip", "inf", "local", S3, "worst10")
    for name, (l, v) in clip.items():
        c, cw = vals("acsincome", f"{l}-clip", "inf", v, S3), vals("acsincome", f"{l}-clip", "inf", v, S3, "worst10")
        dp, nd = vals("acsincome", l, "2", v, S3), vals("acsincome", l, "inf", v, S3)
        say(f"{name:<12} clip only mean {ms(c)} worst10 {ms(cw)} | noise cost (clip - eps2) {paired(c, dp)} | "
            f"clipping cost (noDP - clip) {paired(nd, c)} | minus local-clip: mean {paired(c, lc)}; worst10 "
            f"{paired(cw, lcw)}")
    r = run("acsincome", "perfedavg", "2", 0)
    d = r["data"]
    pos = sum(c["n_test"] * c["positive_rate"] for c in d["clients"]) / sum(c["n_test"] for c in d["clients"])
    say(f"pooled positive rate (test-weighted, approx.) {100 * pos:.1f}%; majority-class accuracy ~{100 * (1 - pos):.1f}%")


def section_wp3():
    say("\n== E. WP3 map (seed 0; mechanism minus local-only, points) ==")
    w = pd.read_csv(RESULTS / "wp3_map.csv")
    w = w[w.partition_seed == 42]
    for setting in ("main", "tuned"):
        for eps in sorted(w.eps.unique(), reverse=True):
            g = w[(w.setting == setting) & (w.eps == eps)]
            if g.K.nunique() < 2:
                continue
            for col in ("mean_fedper_minus_local", "worst10_fedper_minus_local",
                        "mean_finetune_minus_local", "worst10_finetune_minus_local", "mean_local"):
                if col not in g or g[col].isna().all():
                    continue
                grid = g.pivot_table(index="alpha", columns="K", values=col)
                if col == "mean_local":
                    grid = 100 * grid
                say(f"[{setting}] eps {eps:g} {col}\n" + grid.round(1).to_string(na_rep="-"))
    p = pd.read_csv(RESULTS / "wp3_map.csv")
    p = p[(p.setting == "main") & (p.alpha == 0.3) & (p.K == 20)]
    say("base cell by partition draw:\n" + p[["eps", "partition_seed", "mean_fedper_minus_local",
                                               "mean_finetune_minus_local"]].round(1).to_string(index=False))


def main():
    section_tuned()
    section_sync()
    section_lira()
    section_acs()
    section_wp3()
    (RESULTS / "journal_facts.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
