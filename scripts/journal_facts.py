"""Numbers for the journal version's new Results subsections (level 3, Nov 2026), read straight from
results/runs/*.json, results/lira.csv and results/wp3_map.csv. Every number in those subsections must appear here.

  .venv\\Scripts\\python scripts\\journal_facts.py      # -> results/journal_facts.txt, results/who_gains_eps2.csv

Accuracies in %, differences in percentage points. "a +- b" = mean +- SD over seeds; paired differences give the
mean over seeds with a t-based 95% CI and the number of seeds in which the difference is positive.
Final settings (stage B, 11 Dec): CIFAR-10 eps 2 = results/wp1_selection.csv (section K), eps 8 / 0.5 = the
learning-rate check (section O; used by L and M); ACSIncome eps 2 / no DP = section H (ACS_FINAL).
"""
from __future__ import annotations

import json
import math
import re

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
    say("== A. CIFAR-10 at eps 2, main protocol vs the first-round (24-Nov) tuned settings (5 seeds; final picks: K) ==")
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


CURVE_TRACKS = {"fedavg", "local", "fedper", "ifca", "mrmtl"}  # views whose deployed model the training curve tracks


def scores(ds, label, eps, view, seed=0):
    """(test mean, test worst10, val mean) in % for one run, or None if it is missing. Validation comes from the
    view's summary_val, else from a '-val' rerun of the same configuration, else from the last point of the training
    curve when the view is the model the curve tracks (as in select_wp1.py); NaN if none of these exists."""
    r = run(ds, label, eps, seed)
    if r is None or view not in r["views"]:
        return None
    v = r["views"][view]
    val = v.get("summary_val", {}).get("mean")
    if val is None:
        rv = run(ds, f"{label}-val", eps, seed)
        if rv is not None and view in rv["views"] and "summary_val" in rv["views"][view]:
            val = rv["views"][view]["summary_val"]["mean"]
    if val is None and view in CURVE_TRACKS and r["curves"].get("val_mean"):
        val = r["curves"]["val_mean"][-1]
    return 100 * v["summary"]["mean"], 100 * v["summary"]["worst10"], 100 * val if val is not None else float("nan")


def lr_sweep(ds, lab, view, lrs, eps, clip=False):
    """{lr: scores} over the learning rates that have a run; lab(lr, clip) gives the run label."""
    out = {}
    for lr in lrs:
        s = scores(ds, lab(lr, clip), eps, view)
        if s is not None:
            out[lr] = s
    return out


def best(sweep: dict):
    """Learning rate with the highest validation accuracy (test accuracy plays no part), or None."""
    ok = {lr: s for lr, s in sweep.items() if not math.isnan(s[2])}
    return max(ok, key=lambda lr: ok[lr][2]) if ok else None


def fmt_sweep(sweep: dict) -> str:
    return "  ".join(f"{lr:g}: {s[0]:.1f}/{s[1]:.1f} (val {s[2]:.1f})" for lr, s in sorted(sweep.items()))


def lab_factory(base: str, default_lr: float, suffix: str = ""):
    """Run label for `base` (method plus any R/S part) at a learning rate, with or without clipping only."""
    def lab(lr, clip):
        return base + ("-clip" if clip else "") + ("" if lr == default_lr else f"-lr{lr:g}") + suffix
    return lab


def section_picks():
    say("\n== F. WP1 picks after night 1 (CIFAR-10, eps 2, seed 0, by validation mean; results/wp1_selection.csv) ==")
    sel = pd.read_csv(RESULTS / "wp1_selection.csv")
    for view, g in sel.groupby("view", sort=False):
        g = g.sort_values("val_mean", ascending=False).head(3)
        rows = []
        for _, x in g.iterrows():
            setting = " ".join(f"{k}{x[k]:g}" for k in ("R", "S", "lr", "ft", "ms", "pa", "pb", "k", "lam")
                               if k in x and not pd.isna(x[k]))
            rows.append(f"{setting}: val {100 * x.val_mean:.1f}/{100 * x.val_worst10:.1f} test {100 * x.test_mean:.1f}/"
                        f"{100 * x.test_worst10:.1f}{' PICK' if x.picked else ''}")
        say(f"{view:<10} top 3: " + " | ".join(rows))
    say(f"settings tried on seed 0: {len(sel)}")
    for view in ("fedavg", "fedper"):
        g = sel[sel.view == view].pivot_table(index="lr", columns="S", values="val_mean")
        say(f"-- {view}: validation mean (%) by learning rate (rows) and local steps per round S (columns)\n"
            + (100 * g).round(1).to_string(na_rep="-"))


def section_dp_cost_by_lr():
    say("\n== G. CIFAR-10: where the cost of DP comes from, by learning rate (seed 0; test mean/worst10, val mean) ==")
    say("(each condition at its own best learning rate on validation: clipping cost = no DP - clipping only, "
        "noise cost = clipping only - eps 2)")
    lrs = (0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
    for name, base, view in (("Local only", "local", "local"), ("FedPer S5", "fedper-R160-S5", "fedper"),
                             ("DP-FedAvg S1", "fedavg-R800-S1", "fedavg"),
                             ("Fine-tuning S1 (share 10%)", "fedavg-R800-S1", "finetune")):
        lab = lab_factory(base, 0.05)
        sw = {"no DP": lr_sweep("cifar10", lab, view, lrs, "inf"),
              "clip only": lr_sweep("cifar10", lab, view, lrs, "inf", clip=True),
              "eps 2": lr_sweep("cifar10", lab, view, lrs, "2")}
        say(f"-- {name}")
        for cond, s in sw.items():
            say(f"   {cond:<9} {fmt_sweep(s)}")
        b = {cond: best(s) for cond, s in sw.items()}
        if None in b.values():
            continue
        nd, cl, dp = (sw[c][b[c]] for c in ("no DP", "clip only", "eps 2"))
        edge = [c for c in sw if b[c] in (min(sw[c]), max(sw[c]))]
        say(f"   best: no DP lr{b['no DP']:g} {nd[0]:.1f} | clip only lr{b['clip only']:g} {cl[0]:.1f} | eps 2 "
            f"lr{b['eps 2']:g} {dp[0]:.1f} => clipping cost {nd[0] - cl[0]:+.1f}, noise cost {cl[0] - dp[0]:+.1f}, "
            f"total {nd[0] - dp[0]:+.1f} (worst10: {nd[1] - cl[1]:+.1f} / {cl[1] - dp[1]:+.1f})"
            + (f"; pick at grid edge for: {', '.join(edge)}" if edge else ""))


def section_acs_lr():
    say("\n== H. ACSIncome: learning rate (seed 0; test mean/worst10, val mean) ==")
    lrs = (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8)
    picks, mr = {}, {"eps 2": {}, "no DP": {}}  # mr: MR-MTL (lam, lr) -> scores, for the joint pick
    for name, base, view, suffix in (("Local only", "local", "local", ""), ("FedPer", "fedper", "fedper", ""),
                                     ("DP-FedAvg", "fedavg", "fedavg", ""), ("Fine-tuning", "fedavg", "finetune", ""),
                                     ("IFCA", "ifca", "ifca", ""), ("MR-MTL lam 0.001", "mrmtl", "mrmtl", "-lam0.001"),
                                     ("MR-MTL lam 0.01", "mrmtl", "mrmtl", "-lam0.01"),
                                     ("MR-MTL lam 0.1", "mrmtl", "mrmtl", "-lam0.1")):
        lab = lab_factory(base, 0.1, suffix)
        sw = {"no DP": lr_sweep("acsincome", lab, view, lrs, "inf"),
              "clip only": lr_sweep("acsincome", lab, view, lrs, "inf", clip=True),
              "eps 2": lr_sweep("acsincome", lab, view, lrs, "2")}
        say(f"-- {name}")
        for cond, s in sw.items():
            if s:
                say(f"   {cond:<9} {fmt_sweep(s)}")
        b = {cond: best(s) for cond, s in sw.items()}
        if name.startswith("MR-MTL"):  # one row per lambda; the pick is joint over (lambda, lr), below
            for cond in mr:
                mr[cond].update({(float(suffix[4:]), lr): sc for lr, sc in sw[cond].items()})
            continue
        if b["eps 2"] is not None:
            picks[name] = sw["eps 2"][b["eps 2"]]
            nd = sw["no DP"].get(b["no DP"]) if b["no DP"] is not None else None
            edge = len(sw["eps 2"]) > 1 and b["eps 2"] == max(sw["eps 2"])
            edge_nd = len(sw["no DP"]) > 1 and b["no DP"] == max(sw["no DP"])
            say(f"   best eps 2: lr{b['eps 2']:g} {picks[name][0]:.1f}/{picks[name][1]:.1f}"
                + (f" | best no DP: lr{b['no DP']:g} {nd[0]:.1f} => total cost of DP {nd[0] - picks[name][0]:+.1f}"
                   if nd else "") + (" | eps-2 pick at the top of the grid" if edge else "")
                + (" | no-DP pick at the top of the grid" if edge_nd else ""))
    bm = {cond: best(d) for cond, d in mr.items()}
    if bm["eps 2"] is not None:
        picks["MR-MTL"] = mr["eps 2"][bm["eps 2"]]
        (lam, lr), (lam_n, lr_n) = bm["eps 2"], bm["no DP"]
        say(f"-- MR-MTL, joint pick over (lambda, lr): eps 2 lam{lam:g} lr{lr:g} {picks['MR-MTL'][0]:.1f}/"
            f"{picks['MR-MTL'][1]:.1f} | no DP lam{lam_n:g} lr{lr_n:g} {mr['no DP'][bm['no DP']][0]:.1f} => total cost of "
            f"DP {mr['no DP'][bm['no DP']][0] - picks['MR-MTL'][0]:+.1f}")
    say("-- Per-FedAvg step sizes (alpha, beta)")
    pf = {}
    for eps in ("inf", "2"):
        row, pf[eps] = [], {}
        for a, b_ in ((0.03, 0.05), (0.1, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.8), (0.8, 1.6), (1.6, 3.2), (3.2, 6.4),
                      (6.4, 12.8)):
            s = scores("acsincome", "perfedavg" if a == 0.03 else f"perfedavg-pa{a:g}-pb{b_:g}", eps, "perfedavg")
            if s is not None:
                pf[eps][(a, b_)] = s
                row.append(f"({a:g},{b_:g}): {s[0]:.1f}/{s[1]:.1f} (val {s[2]:.1f})")
        say(f"   eps {eps:<3} " + "  ".join(row))
    bp = {eps: best(d) for eps, d in pf.items()}
    if bp["2"] is not None:
        picks["Per-FedAvg"] = pf["2"][bp["2"]]
        say(f"   best eps 2: {bp['2']} {picks['Per-FedAvg'][0]:.1f}/{picks['Per-FedAvg'][1]:.1f}"
            + (f" | best no DP: {bp['inf']} {pf['inf'][bp['inf']][0]:.1f}" if bp["inf"] is not None else "")
            + (" | eps-2 pick at the top of the grid" if bp["2"] == max(pf["2"]) else "")
            + (" | no-DP pick at the top of the grid" if bp["inf"] is not None and bp["inf"] == max(pf["inf"]) else ""))
    if "Local only" in picks:
        lm = picks["Local only"]
        say("-- eps 2, each mechanism at its best rate, minus local-only training at its best rate (seed 0): "
            + "; ".join(f"{n} {s[0] - lm[0]:+.1f}/{s[1] - lm[1]:+.1f}" for n, s in picks.items() if n != "Local only"))


def section_clip_diag():
    say("\n== I. Clipping diagnostic (eps 2, seed 0, C = 1; means over training and clients) ==")
    say("(frac clipped = share of per-example gradients clipped; grad norm = their norm before clipping, in units of C;"
        " cos / norm ratio = clipped against unclipped batch sum; DP-FedAvg runs: federated part only)")
    for ds, label in (("cifar10", "local-diag"), ("cifar10", "local-lr0.1-diag"), ("cifar10", "fedper-diag"),
                      ("cifar10", "fedper-R160-S5-lr0.1-diag"), ("cifar10", "fedavg-diag"),
                      ("cifar10", "fedavg-R800-S1-lr0.2-diag"), ("acsincome", "local-diag"),
                      ("acsincome", "fedper-diag"), ("acsincome", "fedavg-diag")):
        r = run(ds, label, "2", 0)
        if r is None or "clip_diag" not in r:
            continue
        d = r["clip_diag"]
        steps = int(r["config"]["rounds"]) * int(r["config"]["local_steps"])
        nb = len(next(iter(d["per_client"].values()))["frac_clipped"])
        keep = nb if d["queries_per_client"] <= steps else int(nb * steps / d["queries_per_client"])  # drop FT bins
        pc = {c: {f: float(np.mean(v[f][:keep])) for f in d["fields"]} for c, v in d["per_client"].items()}
        col = {f: np.array([pc[c][f] for c in pc]) for f in d["fields"]}
        ov = {f: d["overall"][f][:keep] for f in d["fields"]}
        say(f"{ds:<9} {label:<26} frac clipped {col['frac_clipped'].mean():.2f} (clients {col['frac_clipped'].min():.2f}-"
            f"{col['frac_clipped'].max():.2f}) | grad norm {col['mean_grad_norm'].mean():.1f} (first/last stretch "
            f"{ov['mean_grad_norm'][0]:.1f}/{ov['mean_grad_norm'][-1]:.1f}) | cos {col['cos_clipped_raw'].mean():.2f} | "
            f"norm ratio {col['norm_ratio'].mean():.3f}")


NAMES = {"local": "Local only", "fedper": "FedPer", "finetune": "Fine-tuning", "mrmtl": "MR-MTL",
         "perfedavg": "Per-FedAvg", "ifca": "IFCA", "fedavg": "DP-FedAvg"}
MAIN_LABELS = {"local": "local", "fedper": "fedper", "finetune": "fedavg", "perfedavg": "perfedavg", "ifca": "ifca",
               "fedavg": "fedavg"}  # main protocol (MR-MTL: at its validation-picked lambda, added in main())
PICKS_24NOV = {"local": "local-lr0.1", "fedper": "fedper-R160-S5-lr0.1", "finetune": "fedavg-R800-S1-ft0.5",
               "mrmtl": "mrmtl-lam0.01", "perfedavg": "perfedavg-ms20", "ifca": "ifca-k5",
               "fedavg": "fedavg-R800-S1-lr0.2"}


def pick_label(row) -> str:
    """Run label of a wp1_selection.csv row: the first run id that is not a '-val' rerun."""
    ids = [rid.split("__")[1] for rid in row.run_ids.split()]
    plain = [lab for lab in ids if not lab.endswith("-val")]
    return plain[0] if plain else ids[0][: -len("-val")]


def client_accs(ds, label, eps, view, seed):
    r = run(ds, label, eps, seed)
    return None if r is None or view not in r["views"] else 100 * np.asarray(r["views"][view]["acc_test"], float)


def worst(a, frac):
    s = np.sort(a)
    return float(s[: max(1, math.ceil(frac * len(s)))].mean())


def paired_t(d):
    """Mean, half-width of the t-based 95% CI and two-sided p-value of paired differences d."""
    from scipy import stats
    d = np.asarray(d, float)
    if len(d) < 2:
        return float(d.mean()), float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    p = float(stats.ttest_1samp(d, 0.0).pvalue) if d.std(ddof=1) > 0 else 0.0
    return float(d.mean()), float(h), p


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values for a family {name: p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, run_max, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run_max = max(run_max, min(1.0, (m - i) * p))
        out[k] = run_max
    return out


WHO: list[dict] = []  # per-client gains over local-only training (sections J and K) -> results/who_gains_eps2.csv


def jain_index(a) -> float:
    a = np.asarray(a, float)
    return float(a.sum() ** 2 / (len(a) * (a ** 2).sum()))


def section_tuned_family(title: str, picks: dict, seeds=range(10), tag: str | None = None, main: dict | None = None,
                         main_seeds=range(5)):
    """Tuned comparison at `picks` ({view: label}, eps 2): every seed available, mean / worst-10% / worst-25% of
    client test accuracy and Jain's index, the tuning gain over the main protocol (`main`: {view: label}; the main
    protocol is the five-seed experiment, seeds 0-4: Q53 later ran its MR-MTL setting, lambda 0.01, on seeds 5-9 as
    a tail pick, and section Q uses those runs), paired
    against local-only training by seed (all seeds and seeds >= 1, i.e. without the tuning seed), Holm-adjusted
    p-values over the family, and who gains: per-client differences by client size, per-client 95% CIs over seeds,
    rank correlations with size and label mix. `tag` saves the per-client gains."""
    say(f"\n== {title} ==")
    A = {v: {s: a for s in seeds if (a := client_accs("cifar10", lab, "2", v, s)) is not None}
         for v, lab in picks.items()}
    for v, lab in picks.items():
        if not A[v]:
            say(f"{NAMES[v]:<12} [{lab}] no runs")
            continue
        m = [a.mean() for a in A[v].values()]
        w10 = [worst(a, 0.1) for a in A[v].values()]
        w25 = [worst(a, 0.25) for a in A[v].values()]
        jn = [jain_index(a) for a in A[v].values()]
        sd = lambda x, f=1: f" +- {np.std(x, ddof=1):.{f}f}" if len(x) > 1 else ""
        say(f"{NAMES[v]:<12} [{lab}] seeds {sorted(A[v])}: mean {np.mean(m):.1f}{sd(m)} | worst10 {np.mean(w10):.1f}"
            f"{sd(w10)} | worst25 {np.mean(w25):.1f}{sd(w25)} | Jain {np.mean(jn):.3f}{sd(jn, 3)}")
        if main and v in main:
            M = seed_runs("cifar10", main[v], "2", v, main_seeds)
            say(f"{'':<12}   main protocol [{main[v]}] {stat_cells(M)} | tuning gain (tuned - main, paired by seed): "
                f"{diff_cells(A[v], M)}")
    if "local" not in A or not A["local"]:
        return
    r0 = run("cifar10", picks["local"], "2", min(A["local"]))
    n_tr = np.array([c["n_train"] for c in r0["data"]["clients"]])
    hist = np.array([c["class_hist"] for c in r0["data"]["clients"]], float)
    p_lab = hist / hist.sum(1, keepdims=True)
    ent = -(np.where(p_lab > 0, p_lab * np.log2(np.where(p_lab > 0, p_lab, 1)), 0)).sum(1)
    order = np.argsort(n_tr)
    k3 = round(len(n_tr) / 3)
    groups = {"smallest": order[:k3], "middle": order[k3:len(n_tr) - k3], "largest": order[len(n_tr) - k3:]}
    loc_mean = np.mean([A["local"][s] for s in A["local"]], axis=0)
    weak = int(np.argmin(loc_mean))
    say(f"clients: n_train {n_tr.min()}-{n_tr.max()}; size groups of {len(groups['smallest'])}/{len(groups['middle'])}/"
        f"{len(groups['largest'])}; weakest client under local-only training: #{weak} (n_train {n_tr[weak]}, label "
        f"entropy {ent[weak]:.2f} bits, accuracy {loc_mean[weak]:.1f})")
    pv = {}
    from scipy import stats
    for v in picks:
        if v == "local" or not A[v]:
            continue
        common = sorted(set(A[v]) & set(A["local"]))
        if len(common) < 2:
            say(f"{NAMES[v]:<12} minus local: fewer than two common seeds")
            continue
        parts = []
        for metric, f in (("mean", np.mean), ("worst10", lambda a: worst(a, 0.1)), ("worst25", lambda a: worst(a, 0.25))):
            for subset, ss in (("all", common), ("seeds>=1", [s for s in common if s >= 1])):
                d = [f(A[v][s]) - f(A["local"][s]) for s in ss]
                if len(d) < 2:
                    continue
                mu, h, p = paired_t(d)
                if subset == "all":
                    pv[(v, metric)] = p
                parts.append(f"{metric} ({subset}, n={len(d)}) {mu:+.1f} [{mu - h:+.1f}, {mu + h:+.1f}] "
                             f"{int(np.sum(np.array(d) > 0))}/{len(d)}")
        say(f"{NAMES[v]:<12} minus local: " + " | ".join(parts))
        D = np.array([A[v][s] - A["local"][s] for s in common])  # seeds x clients
        g = []
        for name, idx in groups.items():
            mu, h, _ = paired_t(D[:, idx].mean(1))
            g.append(f"{name} {mu:+.1f} [{mu - h:+.1f}, {mu + h:+.1f}] {int(np.sum(D[:, idx].mean(1) > 0))}/{len(common)}")
        gain = D.mean(0)
        cl = [paired_t(D[:, j]) for j in range(D.shape[1])]  # per client: mean gain, CI half-width, p
        up, down = sum(mu - h > 0 for mu, h, _ in cl), sum(mu + h < 0 for mu, h, _ in cl)
        sn, se = stats.spearmanr(n_tr, gain), stats.spearmanr(ent, gain)
        mw, hw, _ = cl[weak]
        say(f"{'':<12}   who gains: {int(np.sum(gain > 0))}/{len(gain)} clients better off on average; {up} better and "
            f"{down} worse with a per-client 95% CI over {len(common)} seeds excluding 0 (unadjusted) | by size: "
            + "; ".join(g) + f" | Spearman(gain, n_train) {sn.statistic:+.2f} (p {sn.pvalue:.2f}), (gain, label entropy) "
            f"{se.statistic:+.2f} (p {se.pvalue:.2f}) | weakest client {mw:+.1f} [{mw - hw:+.1f}, {mw + hw:+.1f}] "
            f"{int(np.sum(D[:, weak] > 0))}/{len(common)} | per-client gains {gain.min():+.1f} to {gain.max():+.1f}")
        if tag:
            WHO.extend({"family": tag, "view": v, "mechanism": NAMES[v], "label": picks[v], "client": j,
                        "n_train": int(n_tr[j]), "label_entropy": round(float(ent[j]), 3),
                        "local_acc": round(float(loc_mean[j]), 2), "gain": round(cl[j][0], 2),
                        "gain_lo": round(cl[j][0] - cl[j][1], 2), "gain_hi": round(cl[j][0] + cl[j][1], 2),
                        "ci_sign": int(cl[j][0] - cl[j][1] > 0) - int(cl[j][0] + cl[j][1] < 0),  # +1 / -1: CI excludes 0
                        "n_seeds": len(common), "weakest": j == weak} for j in range(len(gain)))
    if pv:
        adj = holm(pv)
        say("Holm-adjusted p (all seeds, family of " + str(len(pv)) + "): " + "; ".join(
            f"{NAMES[v]} {m} {adj[(v, m)]:.3f}" for (v, m) in sorted(adj, key=lambda k: adj[k])))


def who_consistency():
    """Do the same clients gain at the 24-Nov and the final picks? Spearman correlation of per-client gains."""
    from scipy import stats
    w = pd.DataFrame(WHO)
    if w.empty:
        return
    cells = []
    for v in NAMES:
        a = w[(w.family == "24nov") & (w.view == v)].sort_values("client")
        b = w[(w.family == "final") & (w.view == v)].sort_values("client")
        if len(a) and len(a) == len(b):
            r = stats.spearmanr(a.gain.values, b.gain.values)
            cells.append(f"{NAMES[v]} {r.statistic:+.2f} (p {r.pvalue:.2f})")
    say("-- same clients gain at both? Spearman(per-client gain at the 24-Nov picks, at the final picks): "
        + "; ".join(cells))


ACS_FINAL = {  # view -> (run label at the eps-2 pick, at the no-DP pick); seed-0 validation picks (section H)
    "local": ("local-lr1.6", "local-lr0.4"),
    "fedper": ("fedper-lr6.4", "fedper-lr0.8"),
    "finetune": ("fedavg-lr1.6", "fedavg-lr0.4"),
    "mrmtl": ("mrmtl-lr1.6-lam0.01", "mrmtl-lr0.2-lam0.01"),
    "perfedavg": ("perfedavg-pa3.2-pb6.4", "perfedavg-pa0.4-pb0.8"),
    "ifca": ("ifca-lr3.2", "ifca-lr1.6"),
    "fedavg": ("fedavg-lr6.4", "fedavg-lr1.6"),
}
ACS_TAIL_CHECK = "local-lr0.8"  # local at the runner-up rate: 0.1 below the pick on seed-0 val mean, stronger tail


def clip_label(label: str) -> str:
    head, rest = label.split("-", 1)
    return f"{head}-clip-{rest}"


METRIC = {"mean": np.mean, "worst10": lambda a: worst(a, 0.1), "worst25": lambda a: worst(a, 0.25)}


def stat_cells(runs: dict, metrics=("mean", "worst10", "worst25")) -> str:
    """'m+-sd/...' over seeds for each metric of client test accuracy ({seed: client accuracies})."""
    if not runs:
        return "n/a"
    out = []
    for m in metrics:
        x = [METRIC[m](a) for a in runs.values()]
        out.append(f"{np.mean(x):.1f}" + (f"+-{np.std(x, ddof=1):.1f}" if len(x) > 1 else ""))
    return "/".join(out) + f" (n={len(runs)})"


def diff_cells(a: dict, b: dict, metrics=("mean", "worst10", "worst25")) -> str:
    """a minus b, paired by seed: mean difference [t-based 95% CI] and the number of seeds where a is ahead."""
    common = sorted(set(a) & set(b))
    if not common:
        return "n/a"
    out = []
    for m in metrics:
        d = [METRIC[m](a[s]) - METRIC[m](b[s]) for s in common]
        mu, h, _ = paired_t(d)
        out.append(f"{m} {mu:+.1f}" + ("" if math.isnan(h) else f" [{mu - h:+.1f},{mu + h:+.1f}]")
                   + f" {sum(x > 0 for x in d)}/{len(d)}")
    return " ".join(out)


def seed_runs(ds, label, eps, view, seeds) -> dict:
    return {s: a for s in seeds if label and (a := client_accs(ds, label, eps, view, s)) is not None}


CIFAR_LRS = (0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
ACS_LRS = (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8)
CIFAR_B3 = {"local": ("local", ""), "fedper": ("fedper-R800-S1", ""), "finetune": ("fedavg-R800-S1", "-ft0.75"),
            "mrmtl": ("mrmtl", "-lam0.001"), "fedavg": ("fedavg-R800-S1", "")}  # view -> (run base, label suffix)
ACS_B4 = {"local": ("local", "-d1e-06"), "fedper": ("fedper", "-d1e-06"), "finetune": ("fedavg", "-d1e-06"),
          "mrmtl": ("mrmtl", "-lam0.01-d1e-06"), "ifca": ("ifca", "-d1e-06"), "fedavg": ("fedavg", "-d1e-06")}
PF_PAIRS = ((0.2, 0.4), (0.4, 0.8), (0.8, 1.6), (1.6, 3.2), (3.2, 6.4), (6.4, 12.8))


def rate_check():
    """Learning-rate check at eps 8 and 0.5 (approved 9 Dec): one grid step either side of each mechanism's eps-2
    pick, extended until the best rate is interior (seed 0, validation mean; other settings as at eps 2). Returns the
    per-eps picks {(dataset, view, eps): run label} and the report lines of section O."""
    picks, lines = {}, []

    def report(ds, view, eps, sw, fmt, label):
        b = best(sw)
        if b is None:
            lines.append(f"{ds:<9} {NAMES[view]:<12} eps {eps:<3} no runs")
            return
        ranked = sorted((s[2] for s in sw.values() if not math.isnan(s[2])), reverse=True)
        keys = sorted(sw)
        picks[(ds, view, eps)] = label(b)
        lines.append(f"{ds:<9} {NAMES[view]:<12} eps {eps:<3} "
                     + "  ".join(f"{fmt(k)}: {s[0]:.1f}/{s[1]:.1f} (val {s[2]:.2f})" for k, s in sorted(sw.items()))
                     + f" => pick {fmt(b)}" + (f", val lead {ranked[0] - ranked[1]:.4f}" if len(ranked) > 1 else "")
                     + (" [AT AN EDGE OF THE TRIED RANGE]" if len(keys) < 3 or b in (keys[0], keys[-1]) else ""))

    for ds, grid, lrs, default in (("cifar10", CIFAR_B3, CIFAR_LRS, 0.05), ("acsincome", ACS_B4, ACS_LRS, 0.1)):
        for view, (base, suffix) in grid.items():
            lab = lab_factory(base, default, suffix)
            for eps in ("8", "0.5"):
                report(ds, view, eps, lr_sweep(ds, lab, view, lrs, eps), lambda k: f"lr{k:g}", lambda k: lab(k, False))
    pf = lambda ab: f"perfedavg-pa{ab[0]:g}-pb{ab[1]:g}-d1e-06"
    for eps in ("8", "0.5"):
        sw = {ab: s for ab in PF_PAIRS if (s := scores("acsincome", pf(ab), eps, "perfedavg")) is not None}
        report("acsincome", "perfedavg", eps, sw, lambda ab: f"({ab[0]:g},{ab[1]:g})", pf)
    return picks, lines


def rate_str(label: str, default: float) -> str:
    if (m := re.search(r"-pa([0-9.]+)-pb([0-9.]+)", label)):
        return f"({m.group(1)},{m.group(2)})"
    m = re.search(r"-lr([0-9.]+)", label)
    return f"{float(m.group(1)) if m else default:g}"


def cifar_eps2_picks() -> dict:
    sel = pd.read_csv(RESULTS / "wp1_selection.csv")
    return {x.view: pick_label(x) for _, x in sel[sel.picked].iterrows()}


def section_acs_final(picks: dict, seeds=(0, 1, 2)):
    say("\n== L. ACSIncome final rerun at the tuned settings (stage B4; private runs delta 1e-6), seeds 0-2 ==")
    say("(no DP at the no-DP pick; clipping only and eps 2 at the eps-2 pick (section H); eps 8 / 0.5 at the per-eps "
        "picks (section O); 'carried' = eps 8 / 0.5 at the eps-2 pick. Mean / worst-10% of client test accuracy, mean "
        "+- SD over seeds, n = seeds. 'Local 0.8' = local-only training at its eps-2 runner-up rate, the tail check)")
    eps_of = {"no DP": "inf", "clip only": "inf", "eps 8": "8", "eps 2": "2", "eps 0.5": "0.5", "eps 8 carried": "8",
              "eps 0.5 carried": "0.5"}

    def label(view, cond):
        p2, pn = ACS_FINAL[view]
        if cond == "no DP":
            return pn
        if cond == "clip only":
            return clip_label(p2)
        if cond in ("eps 2", "eps 8 carried", "eps 0.5 carried"):
            return p2 + "-d1e-06"
        return picks.get(("acsincome", view, eps_of[cond]))

    A = {v: {c: seed_runs("acsincome", label(v, c), e, v, seeds) for c, e in eps_of.items()} for v in ACS_FINAL}
    for v in ACS_FINAL:
        say(f"{NAMES[v]:<12} [no DP {label(v, 'no DP')} | eps 8 {label(v, 'eps 8')} | eps 2 {label(v, 'eps 2')} | eps 0.5 "
            f"{label(v, 'eps 0.5')}] " + "  ".join(f"{c} {stat_cells(A[v][c], ('mean', 'worst10'))}" for c in eps_of
                                                    if A[v][c]))
    tail = seed_runs("acsincome", ACS_TAIL_CHECK + "-d1e-06", "2", "local", seeds)
    say(f"{'Local 0.8':<12} [{ACS_TAIL_CHECK}-d1e-06] eps 2 {stat_cells(tail, ('mean', 'worst10'))}")
    say("-- cost of DP at eps 2 (mean accuracy, averaged over seeds): total = no DP - eps 2; clipping = no DP - clip only;"
        " noise = clip only - eps 2")
    for v in ACS_FINAL:
        mm = {c: np.mean([a.mean() for a in A[v][c].values()]) for c in ("no DP", "clip only", "eps 2") if A[v][c]}
        if len(mm) == 3:
            say(f"   {NAMES[v]:<12} total {mm['no DP'] - mm['eps 2']:+.1f}  clipping {mm['no DP'] - mm['clip only']:+.1f}"
                f"  noise {mm['clip only'] - mm['eps 2']:+.1f}")
    say("-- minus Local only under the same condition, paired by seed: mean / worst-10% [95% CI], seeds ahead")
    for v in ACS_FINAL:
        if v != "local":
            say(f"   {NAMES[v]:<12} " + " || ".join(
                f"{c}: {diff_cells(A[v][c], A['local'][c], ('mean', 'worst10'))}"
                for c in ("no DP", "eps 8", "eps 2", "eps 0.5", "eps 0.5 carried") if A[v][c] and A["local"][c]))
    say("-- minus Local 0.8 at eps 2 (tail check), paired by seed")
    for v in ACS_FINAL:
        if v != "local":
            say(f"   {NAMES[v]:<12} {diff_cells(A[v]['eps 2'], tail, ('mean', 'worst10'))}")
    say("-- re-tuned (per-eps pick) minus carried over (eps-2 pick), paired by seed")
    for v in ACS_FINAL:
        cells = []
        for e in ("8", "0.5"):
            same = label(v, f"eps {e}") == label(v, f"eps {e} carried")
            cells.append(f"eps {e}: " + ("same rate" if same else diff_cells(A[v][f"eps {e}"], A[v][f"eps {e} carried"],
                                                                           ("mean", "worst10"))))
        say(f"   {NAMES[v]:<12} " + " || ".join(cells))
    say("-- spread of worst-10% accuracy across the seven mechanisms (highest minus lowest 3-seed mean)")
    for c in ("eps 8 carried", "eps 8", "eps 2", "eps 0.5 carried", "eps 0.5"):
        w = {v: np.mean([worst(a, 0.1) for a in A[v][c].values()]) for v in ACS_FINAL if A[v][c]}
        hi, lo = max(w, key=w.get), min(w, key=w.get)
        say(f"   {c:<16} {w[hi] - w[lo]:.1f} ({NAMES[hi]} {w[hi]:.1f}, {NAMES[lo]} {w[lo]:.1f})")
    say("-- IFCA: clients per cluster at the end of training (k = 3, largest first; one entry per seed)")
    for c in ("no DP", "eps 8", "eps 2", "eps 0.5"):
        sizes = []
        for s in seeds:
            r = run("acsincome", label("ifca", c), eps_of[c], s)
            if r is not None:
                k = int(r["config"]["ifca_k"])
                sizes.append("/".join(map(str, sorted(np.bincount(r["views"]["ifca"]["final_assign"], minlength=k),
                                                      reverse=True))))
        say(f"   {c:<8} [{label('ifca', c)}] " + ", ".join(sizes))
    say("-- sex gaps, pooled over states (demographic-parity gap / equal-opportunity gap, pts, mean over seeds)")
    for v in ACS_FINAL:
        cells = []
        for c in ("no DP", "eps 2", "eps 0.5"):
            rs = [r for s in seeds if (r := run("acsincome", label(v, c), eps_of[c], s)) is not None
                  and "group" in r["views"].get(v, {})]
            if rs:
                dpg = np.mean([100 * r["views"][v]["group"]["pooled"]["dp_gap"] for r in rs])
                eog = np.mean([100 * r["views"][v]["group"]["pooled"]["eo_gap"] for r in rs])
                cells.append(f"{c} {dpg:.1f} / {eog:.1f} (n={len(rs)})")
        say(f"   {NAMES[v]:<12} " + " | ".join(cells))


def section_cifar_budgets(picks: dict, seeds=(0, 1, 2)):
    say("\n== M. CIFAR-10 across budgets: each mechanism at its per-eps pick (section O; eps 2 = wp1_selection.csv), "
        "seeds 0-2 ==")
    say("(mean / worst-10% / worst-25% of client test accuracy, mean +- SD over seeds; differences paired by seed with a "
        "t-based 95% CI and the number of seeds ahead; 'carried' = the eps-2 pick run at eps 8 / 0.5)")
    p2 = cifar_eps2_picks()
    views = tuple(CIFAR_B3)
    lab = lambda v, e: p2[v] if e == "2" else picks.get(("cifar10", v, e))
    P = {(v, e): seed_runs("cifar10", lab(v, e), e, v, seeds) for v in views for e in ("8", "2", "0.5")}
    C = {(v, e): seed_runs("cifar10", p2[v], e, v, seeds) for v in views for e in ("8", "0.5")}
    for e in ("8", "2", "0.5"):
        say(f"-- eps {e}")
        for v in views:
            say(f"   {NAMES[v]:<12} [{lab(v, e)}] {stat_cells(P[(v, e)])}"
                + ("" if v == "local" else f" | minus local: {diff_cells(P[(v, e)], P[('local', e)])}"))
    say("-- re-tuned (per-eps pick) minus carried over (eps-2 pick), paired by seed")
    for e in ("8", "0.5"):
        for v in views:
            say(f"   eps {e:<3} {NAMES[v]:<12} carried [{p2[v]}] {stat_cells(C[(v, e)])} -> re-tuned "
                f"{stat_cells(P[(v, e)])} | {diff_cells(P[(v, e)], C[(v, e)])}")
    say("-- minus local, carried over (each mechanism and local-only training at their eps-2 picks), paired by seed")
    for e in ("8", "0.5"):
        for v in views:
            if v != "local":
                say(f"   eps {e:<3} {NAMES[v]:<12} {diff_cells(C[(v, e)], C[('local', e)])}")


def section_cifar_decomp(seeds=(0, 1, 2)):
    say("\n== N. CIFAR-10: where the cost of DP comes from, seeds 0-2, each condition at its own best rate (seed-0 "
        "validation, as in section G) ==")
    say("(clipping cost = no DP - clipping only; noise cost = clipping only - eps 2; total = no DP - eps 2; mean / "
        "worst-10% of client test accuracy; differences paired by seed [95% CI], seeds positive)")
    R = {}
    for name, base, view in (("Local only", "local", "local"), ("FedPer S5", "fedper-R160-S5", "fedper"),
                             ("DP-FedAvg S1", "fedavg-R800-S1", "fedavg"),
                             ("Fine-tuning S1 (share 10%)", "fedavg-R800-S1", "finetune")):
        lab = lab_factory(base, 0.05)
        R[name] = {}
        for cond, eps, clip in (("no DP", "inf", False), ("clip only", "inf", True), ("eps 2", "2", False)):
            b = best(lr_sweep("cifar10", lab, view, CIFAR_LRS, eps, clip))
            if b is not None:
                R[name][cond] = (b, seed_runs("cifar10", lab(b, clip), eps, view, seeds))
        if len(R[name]) < 3:
            continue
        r = {c: x[1] for c, x in R[name].items()}
        say(f"-- {name}: " + " | ".join(f"{c} lr{b:g} {stat_cells(x, ('mean', 'worst10'))}"
                                       for c, (b, x) in R[name].items()))
        say(f"   clipping cost {diff_cells(r['no DP'], r['clip only'], ('mean', 'worst10'))} || noise cost "
            f"{diff_cells(r['clip only'], r['eps 2'], ('mean', 'worst10'))} || total "
            f"{diff_cells(r['no DP'], r['eps 2'], ('mean', 'worst10'))}")
    say("-- minus local-only training under the same condition (both at their own best rates), paired by seed")
    for name in R:
        if name != "Local only" and len(R[name]) == 3:
            say(f"   {name:<27} " + " || ".join(f"{c}: {diff_cells(R[name][c][1], R['Local only'][c][1], ('mean', 'worst10'))}"
                                               for c in ("no DP", "clip only", "eps 2")))


def section_rate_check(picks: dict, lines: list):
    say("\n== O. Learning-rate check at eps 8 and 0.5 (seed 0; per rate: test mean/worst10 and val mean; pick = highest "
        "val mean; ACSIncome at delta 1e-6) ==")
    OUT.extend(lines)
    p2 = cifar_eps2_picks()
    say("-- picked rates at eps 8 / 2 / 0.5 (eps 2: wp1_selection.csv for CIFAR-10, section H for ACSIncome)")
    for ds, views, default in (("cifar10", tuple(CIFAR_B3), 0.05), ("acsincome", tuple(ACS_B4) + ("perfedavg",), 0.1)):
        for v in views:
            labs = (picks.get((ds, v, "8")), p2[v] if ds == "cifar10" else ACS_FINAL[v][0], picks.get((ds, v, "0.5")))
            say(f"   {ds:<9} {NAMES[v]:<12} " + " / ".join(rate_str(x, default) if x else "n/a" for x in labs))


def section_extras():
    """P. Numbers for the full paper that the Results draft did not need: run inventory and compute, budget
    adherence, communication and run time of the tuned picks, client sizes (for the sqrt(K) noise argument), the
    global model in the WP3 map, and the settings that tail selection (seed-0 validation worst-10%) would pick."""
    say("\n== P. Paper extras: runs and compute, budget adherence, cost of the tuned picks, client sizes, WP3 global "
        "model, tail-selected picks ==")
    files = sorted(RUNS.glob("*.json"))
    n_ok, secs, by_ds, over = 0, 0.0, {}, []
    q_uniform, q_exact, q_ftbranch, q_other = 0, 0, 0, []
    for p in files:
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("status") != "ok":
            continue
        n_ok += 1
        t = float(r["cost"]["time_total_s"])
        secs += t
        ds = r["config"]["dataset"]
        by_ds[ds] = by_ds.get(ds, 0.0) + t
        pr = r["privacy"]
        if pr["private"] and not pr.get("clip_only"):
            over.append(pr["epsilon_spent"] - pr["epsilon_target"])
        # query counting: every client answered the same number of queries, equal to the calibrated schedule, or
        # (DP-FedAvg runs that also produce the fine-tuned models) the schedule plus exactly the fine-tuning branch
        obs = pr["observed_queries_per_client"]
        want = [pr["grad_queries_per_client"], pr["loss_queries_per_client"]]
        if len(obs) != 1:
            q_other.append(p.name)
            continue
        q_uniform += 1
        cfg = r["config"]
        branch = round(float(cfg.get("ft_fraction") or 0) * cfg["rounds"] * cfg["local_steps"])
        if list(obs[0]) == want:
            q_exact += 1
        elif "finetune" in r["views"] and obs[0][1] == want[1] and obs[0][0] - want[0] == branch:
            q_ftbranch += 1
        else:
            q_other.append(p.name)
    say(f"run files {len(files)}, finished (status ok) {n_ok}; total run time {secs / 3600:.1f} h ("
        + ", ".join(f"{k} {v / 3600:.1f} h" for k, v in sorted(by_ds.items())) + ")")
    say(f"private runs with noise: {len(over)}; epsilon spent minus target: max {max(over):+.5f}, min "
        f"{min(over):+.5f}; runs above target: {sum(o > 1e-9 for o in over)}")
    say(f"query counts: same number for every client in {q_uniform} runs; equal to the calibrated schedule in "
        f"{q_exact}; schedule plus exactly the fine-tuning branch (DP-FedAvg runs with the fine-tuned view) in "
        f"{q_ftbranch}; other {len(q_other)}" + (f" {q_other[:5]}" if q_other else ""))

    say("-- CIFAR-10, eps 2: communication and run time of each pick (seed 0 for communication; time = mean over "
        "available seeds), main protocol for comparison")
    picks = cifar_eps2_picks()
    lam = mrmtl_choice("cifar10", float(defaults("cifar10")["dirichlet_alpha"]), 2.0)
    main_l = dict(MAIN_LABELS, mrmtl=f"mrmtl-lam{lam:g}")
    for view in ("local", "fedper", "finetune", "mrmtl", "perfedavg", "ifca", "fedavg"):
        cells = []
        for tag, lab in (("tuned", picks[view]), ("main", main_l[view])):
            r0 = run("cifar10", lab, "2", 0)
            if r0 is None:
                cells.append(f"{tag} [{lab}] n/a")
                continue
            c = r0["views"][view]["comm"]
            ts = [rr["cost"]["time_total_s"] for s in range(10) if (rr := run("cifar10", lab, "2", s)) is not None]
            pr = r0["privacy"]
            cells.append(f"{tag} [{lab}] rounds {c['rounds']} total {c['total_MB'] / 1000:.2f} GB "
                         f"({c['MB_per_round']:.1f} MB/round), run time {np.mean(ts) / 60:.1f} min (n={len(ts)}), "
                         f"sigma {pr['sigma']:.2f}, queries {pr['grad_queries_per_client']} grad + "
                         f"{pr['loss_queries_per_client']} loss")
        say(f"   {NAMES[view]:12s} " + " | ".join(cells))

    say("-- noise multiplier sigma of local-only training (800 gradient queries on CIFAR-10, delta 1e-5; 300 on "
        "ACSIncome, delta 1e-6) by eps")
    for ds, lab, d in (("cifar10", "local-lr0.1", ""), ("acsincome", "local-lr1.6", "-d1e-06")):
        cells = []
        for eps in ("8", "4", "2", "1", "0.5", "0.3"):
            r0 = run(ds, lab + d, eps, 0) or run(ds, ("local" if ds == "cifar10" else lab) + d, eps, 0)
            if r0 is not None:
                cells.append(f"eps {eps}: {r0['privacy']['sigma']:.2f} (q {r0['privacy']['sample_rate']:g})")
        say(f"   {ds:9s} " + "; ".join(cells))

    say("-- client sizes (training records)")
    for ds, lab, eps in (("cifar10", "local-lr0.1", "2"), ("acsincome", "local-lr1.6-d1e-06", "2")):
        r0 = run(ds, lab, eps, 0)
        n = np.array([c["n_train"] for c in r0["data"]["clients"]], float)
        p = n / n.sum()
        say(f"   {ds:9s} K {len(n)}; n_train total {int(n.sum())}, min {int(n.min())}, median {int(np.median(n))}, "
            f"max {int(n.max())}; p_k {p.min():.4f}..{p.max():.4f}; sqrt(K) {math.sqrt(len(n)):.2f}; "
            f"sqrt(K)*p_k {math.sqrt(len(n)) * p.min():.3f}..{math.sqrt(len(n)) * p.max():.3f} "
            f"(noise std of the averaged per-step update relative to the client's own DP-SGD noise, S = 1)")

    say("-- WP3 map, global model (DP-FedAvg, main settings, seed 0, partition 42): mean accuracy minus local-only "
        "training (pts; rows alpha, columns K)")
    w = pd.read_csv(RESULTS / "wp3_map.csv")
    w = w[(w.setting == "main") & (w.partition_seed == 42)]
    for eps in (math.inf, 2.0, 0.5):
        g = w[w.eps == eps].pivot_table(index="alpha", columns="K", values="mean_fedavg_minus_local")
        say(f"   eps {eps:g}\n" + "\n".join("   " + line for line in g.round(1).to_string().splitlines()))
    a10 = w[w.alpha == 10.0]
    for eps in (math.inf, 2.0, 0.5):
        s = a10[a10.eps == eps].sort_values("K")
        say(f"   alpha 10, eps {eps:g}: global minus FedPer by K " + ", ".join(
            f"K{int(k)} {g_ - f_:+.1f}" for k, g_, f_ in zip(s.K, s.mean_fedavg_minus_local, s.mean_fedper_minus_local)))

    say("-- tail selection: each mechanism's best seed-0 setting by validation worst-10% (wp1_selection.csv), "
        "against the mean-selected pick")
    sel = pd.read_csv(RESULTS / "wp1_selection.csv")
    for view, g in sel.groupby("view"):
        tail = g.sort_values("val_worst10", ascending=False).iloc[0]
        mean_pick = g[g.picked].iloc[0]
        lab = pick_label(tail)
        n_seeds = sum(run("cifar10", lab, "2", s) is not None for s in range(10))
        say(f"   {NAMES.get(view, view):12s} tail pick [{lab}] val {100 * tail.val_mean:.1f}/{100 * tail.val_worst10:.1f} "
            f"test {100 * tail.test_mean:.1f}/{100 * tail.test_worst10:.1f} (seeds run: {n_seeds}) | mean pick "
            f"[{pick_label(mean_pick)}] val {100 * mean_pick.val_mean:.1f}/{100 * mean_pick.val_worst10:.1f} "
            f"| settings {len(g)}")


def tail_picks() -> dict:
    """Each mechanism's best seed-0 setting by validation worst-10% in results/wp1_selection.csv ({view: run label})."""
    sel = pd.read_csv(RESULTS / "wp1_selection.csv")
    return {view: pick_label(g.sort_values("val_worst10", ascending=False).iloc[0]) for view, g in sel.groupby("view")}


def section_tail_selected():
    """Q53/Q53b (12 Dec): every mechanism at its tail pick, on the seeds of its mean pick (ten for local-only training,
    FedPer, MR-MTL and fine-tuning; five for IFCA, Per-FedAvg and DP-FedAvg, whose tail pick is its mean pick).
    Compared with local-only training's tail pick (same rule for every mechanism; full family as in section K), with
    local-only training's mean pick (the baseline of section K), and with each mechanism's own mean pick."""
    tail, mean = tail_picks(), cifar_eps2_picks()
    section_tuned_family("Q. Tail-selected comparison (Q53/Q53b): every mechanism at its tail pick (seed-0 validation "
                         "worst-10%; CIFAR-10, eps 2), against local-only training's tail pick", tail)
    L = seed_runs("cifar10", mean["local"], "2", "local", range(10))
    say(f"-- against local-only training's mean pick [{mean['local']}] {stat_cells(L)}, paired by seed "
        "(mean, worst-10%, worst-25%: difference [95% CI] and seeds ahead)")
    pv = {}
    for v, lab in tail.items():
        T = seed_runs("cifar10", lab, "2", v, range(10))
        common = sorted(set(T) & set(L))
        for m in METRIC:
            if len(common) >= 2:
                pv[(v, m)] = paired_t([METRIC[m](T[s]) - METRIC[m](L[s]) for s in common])[2]
        say(f"   {NAMES[v]:<12} tail pick [{lab}] {stat_cells(T)} | minus local's mean pick: {diff_cells(T, L)}")
    if pv:
        adj = holm(pv)
        say("   Holm-adjusted p (family of " + str(len(pv)) + "): " + "; ".join(
            f"{NAMES[v]} {m} {adj[(v, m)]:.3f}" for (v, m) in sorted(adj, key=lambda k: adj[k])))
    say("-- each mechanism: tail pick minus its own mean pick, paired by seed (what the selection rule changes)")
    for v, lab in tail.items():
        if lab == mean[v]:
            say(f"   {NAMES[v]:<12} same setting under both rules [{lab}]")
            continue
        T = seed_runs("cifar10", lab, "2", v, range(10))
        M = seed_runs("cifar10", mean[v], "2", v, range(10))
        say(f"   {NAMES[v]:<12} tail [{lab}] {stat_cells(T)} | mean pick [{mean[v]}] {stat_cells(M)} | "
            f"tail minus mean pick: {diff_cells(T, M)}")


def on_partition(label: str, draw: int) -> str:
    """Label of the same setting on partition draw `draw`: label_of puts '-ps<draw>' right after the method (the labels
    used here have no -qffl, -a or -K part). Draw 42 is the default and carries no tag."""
    if draw == 42:
        return label
    method, sep, rest = label.partition("-")
    return f"{method}-ps{draw}{sep}{rest}"


def diff_list(name: str, d: list) -> str:
    """Mean of the differences d [t-based 95% CI] and how many are positive."""
    if not d:
        return f"{name} n/a"
    mu, h, _ = paired_t(d)
    return (f"{name} {mu:+.1f}" + ("" if math.isnan(h) else f" [{mu - h:+.1f},{mu + h:+.1f}]")
            + f" {sum(x > 0 for x in d)}/{len(d)}")


def section_partitions(seeds=(0, 1, 2), draws=(42, 43, 44, 45, 46, 47, 48), nodp_draws=(42, 43, 44),
                       rate_draws=(42, 43, 44)):
    """Q51a/Q51b and Q54a/Q54b (12-13 Dec): tuned local-only training and FedPer on more partition draws at the settings
    tuned on partition 42 (eps 2: the final picks of section K, draws 43-48; no DP: the best seed-0 validation rate, as
    in section N, draws 43-44), not re-tuned; seeds 0-2 on every draw. Q54b checks the eps-2 rates on draws 43 and 44:
    each method's two neighbouring rates at seed 0, picked on validation mean as in section O."""
    say("\n== R. Partition check (Q51a/Q51b, Q54a/Q54b): tuned local-only training and FedPer on more partition draws "
        "at the settings tuned on partition 42 (not re-tuned); CIFAR-10, seeds 0-2 ==")
    say("(mean / worst-10% / worst-25% of client test accuracy, mean +- SD over seeds; FedPer minus local-only training "
        "paired by seed: difference [95% CI] and seeds ahead; 'pooled' = every partition-seed pair as one sample; "
        "'over draws' = t over the per-draw mean differences, with the partition as the unit, and draws ahead)")
    p2 = cifar_eps2_picks()
    for draw in draws:
        r = run("cifar10", on_partition(p2["local"], draw), "2", seeds[0])
        if r is None:
            continue
        n = np.array([c["n_train"] for c in r["data"]["clients"]])
        k = [int((np.asarray(c["class_hist"]) >= 0.05 * sum(c["class_hist"])).sum()) for c in r["data"]["clients"]]
        say(f"   partition {draw}: training images per client {n.min()}..{n.max()} (median {np.median(n):g}, total "
            f"{n.sum()}); classes holding >= 5% of a client's images: median {np.median(k):g}, range {min(k)}..{max(k)}")
    nodp = {}
    for v, base in (("local", "local"), ("fedper", "fedper-R160-S5")):
        lab = lab_factory(base, 0.05)
        b = best(lr_sweep("cifar10", lab, v, CIFAR_LRS, "inf", False))
        nodp[v] = None if b is None else lab(b, False)
    lead = {}  # {cond: {metric: {draw: mean over seeds of FedPer minus local-only}}}
    for cond, eps, picks, cond_draws, all_seeds in (
            ("eps 2", "2", {v: p2[v] for v in ("local", "fedper")}, draws, range(10)),
            ("no DP", "inf", nodp, nodp_draws, seeds)):
        say(f"-- {cond}: local-only [{picks['local']}], FedPer [{picks['fedper']}]")
        pooled, per_draw = {m: [] for m in METRIC}, {m: {} for m in METRIC}
        for draw in cond_draws:
            L = seed_runs("cifar10", on_partition(picks["local"], draw), eps, "local", seeds)
            F = seed_runs("cifar10", on_partition(picks["fedper"], draw), eps, "fedper", seeds)
            say(f"   partition {draw}: local-only {stat_cells(L)} | FedPer {stat_cells(F)} | FedPer minus local: "
                f"{diff_cells(F, L)}")
            common = sorted(set(L) & set(F))
            for m in METRIC:
                d = [METRIC[m](F[s]) - METRIC[m](L[s]) for s in common]
                pooled[m] += d
                if d:
                    per_draw[m][draw] = float(np.mean(d))
        lead[cond] = per_draw
        if list(all_seeds) != list(seeds):
            L = seed_runs("cifar10", picks["local"], eps, "local", all_seeds)
            F = seed_runs("cifar10", picks["fedper"], eps, "fedper", all_seeds)
            say(f"   partition 42, every seed: local-only {stat_cells(L)} | FedPer {stat_cells(F)} | FedPer minus "
                f"local: {diff_cells(F, L)}")
        say("   pooled:     " + " ".join(diff_list(m, pooled[m]) for m in METRIC))
        say("   over draws: " + " ".join(diff_list(m, list(per_draw[m].values())) for m in METRIC))
        if cond == "eps 2":
            say(f"   over the no-DP draws ({', '.join(map(str, nodp_draws))}) only: " + " ".join(
                diff_list(m, [per_draw[m][d] for d in nodp_draws if d in per_draw[m]]) for m in METRIC))
    both = [d for d in nodp_draws if all(d in lead[c]["mean"] for c in lead)]
    say("-- what DP does to FedPer's lead (lead without DP minus lead at eps 2, per draw; seeds 0-2): " + " | ".join(
        f"{m} " + ", ".join(f"{d}: {lead['no DP'][m][d] - lead['eps 2'][m][d]:+.1f}" for d in both) for m in METRIC))
    others = {v: p2[v] for v in ("mrmtl", "finetune")}
    say("-- eps 2, the two other mechanisms level with local-only training on draw 42 (Q55): " + ", ".join(
        f"{NAMES[v]} [{lab}]" for v, lab in others.items()) + "; minus local-only training [" + p2["local"] + "], "
        "paired by seed")
    for v, lab in others.items():
        per_draw = {m: [] for m in METRIC}
        for draw in draws:
            L = seed_runs("cifar10", on_partition(p2["local"], draw), "2", "local", seeds)
            X = seed_runs("cifar10", on_partition(lab, draw), "2", v, seeds)
            say(f"   {NAMES[v]:<12} partition {draw}: {stat_cells(X)} | minus local: {diff_cells(X, L)}")
            common = sorted(set(L) & set(X))
            for m in METRIC:
                d = [METRIC[m](X[s]) - METRIC[m](L[s]) for s in common]
                if d:
                    per_draw[m].append(float(np.mean(d)))
        say(f"   {NAMES[v]:<12} over draws: " + " ".join(diff_list(m, per_draw[m]) for m in METRIC))
    say("-- rate check at eps 2 (seed 0; per rate: test mean/worst10 (val mean); pick = highest val mean, as in "
        "section O; draw 42 = the original grid)")
    carried = {v: float(m.group(1)) if (m := re.search(r"-lr([0-9.]+)$", p2[v])) else 0.05 for v in ("local", "fedper")}
    for draw in rate_draws:
        cells, sweeps, picked = [], {}, {}
        for name, v, base, lrs in (("local-only", "local", "local", (0.05, 0.1, 0.2)),
                                   ("FedPer S1", "fedper", "fedper-R800-S1", (0.1, 0.2, 0.4))):
            lab = lab_factory(base, 0.05)
            sw = lr_sweep("cifar10", lambda lr, clip, lab=lab, draw=draw: on_partition(lab(lr, clip), draw), v, lrs, "2")
            b = best(sw)
            sweeps[v], picked[v] = sw, b
            cells.append(f"{name} {fmt_sweep(sw)} => pick {'n/a' if b is None else f'{b:g}'}")
        say(f"   partition {draw}: " + " | ".join(cells))
        lead = lambda r: tuple(sweeps["fedper"][r["fedper"]][i] - sweeps["local"][r["local"]][i] for i in (0, 1))
        if all(carried[v] in sweeps[v] and picked[v] in sweeps[v] for v in carried):
            c, p = lead(carried), lead(picked)
            say(f"      seed-0 FedPer minus local-only (test mean / worst10): at the draw-42 rates {c[0]:+.1f} / {c[1]:+.1f}; "
                f"at this draw's validation picks {p[0]:+.1f} / {p[1]:+.1f}")


def main():
    section_tuned()
    section_sync()
    section_lira()
    section_acs()
    section_wp3()
    section_picks()
    section_dp_cost_by_lr()
    section_acs_lr()
    section_clip_diag()
    section_tuned_family("J. Tuned comparison at the 24-Nov picks (CIFAR-10, eps 2; check against the 7 Dec analysis)",
                         PICKS_24NOV, tag="24nov")
    lam = mrmtl_choice("cifar10", float(defaults("cifar10")["dirichlet_alpha"]), 2.0)
    section_tuned_family("K. Tuned comparison at the final picks (results/wp1_selection.csv; CIFAR-10, eps 2)",
                         cifar_eps2_picks(), tag="final", main=dict(MAIN_LABELS, mrmtl=f"mrmtl-lam{lam:g}"))
    who_consistency()
    picks, rc_lines = rate_check()
    section_acs_final(picks)
    section_cifar_budgets(picks)
    section_cifar_decomp()
    section_rate_check(picks, rc_lines)
    section_extras()
    section_tail_selected()
    section_partitions()
    pd.DataFrame(WHO).to_csv(RESULTS / "who_gains_eps2.csv", index=False)
    (RESULTS / "journal_facts.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
