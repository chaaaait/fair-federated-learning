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


def section_dp_cost_by_lr():
    say("\n== G. CIFAR-10: where the cost of DP comes from, by learning rate (seed 0; test mean/worst10, val mean) ==")
    say("(each condition at its own best learning rate on validation: clipping cost = no DP - clipping only, "
        "noise cost = clipping only - eps 2)")
    lrs = (0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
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
        for a, b_ in ((0.03, 0.05), (0.1, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.8), (0.8, 1.6), (1.6, 3.2), (3.2, 6.4)):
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


def section_tuned_family(title: str, picks: dict, seeds=range(10)):
    """Tuned comparison at `picks` ({view: label}, eps 2): every seed available, mean / worst-10% / worst-25% of
    client test accuracy, paired against local-only training by seed (all seeds and seeds >= 1, i.e. without the
    tuning seed), Holm-adjusted p-values over the family, and who gains: per-client differences by client size."""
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
        sd = lambda x: f" +- {np.std(x, ddof=1):.1f}" if len(x) > 1 else ""
        say(f"{NAMES[v]:<12} [{lab}] seeds {sorted(A[v])}: mean {np.mean(m):.1f}{sd(m)} | worst10 {np.mean(w10):.1f}"
            f"{sd(w10)} | worst25 {np.mean(w25):.1f}{sd(w25)}")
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
        rs = stats.spearmanr(n_tr, gain).statistic
        re = stats.spearmanr(ent, gain).statistic
        say(f"{'':<12}   who gains: {int(np.sum(gain > 0))}/{len(gain)} clients better off | by size: " + "; ".join(g)
            + f" | Spearman(gain, n_train) {rs:+.2f}, (gain, label entropy) {re:+.2f} | weakest client {gain[weak]:+.1f}")
    if pv:
        adj = holm(pv)
        say("Holm-adjusted p (all seeds, family of " + str(len(pv)) + "): " + "; ".join(
            f"{NAMES[v]} {m} {adj[(v, m)]:.3f}" for (v, m) in sorted(adj, key=lambda k: adj[k])))


ACS_FINAL = {  # view -> (run label at the eps-2 pick, at the no-DP pick); seed-0 validation picks (section H)
    "local": ("local-lr1.6", "local-lr0.4"),
    "fedper": ("fedper-lr6.4", "fedper-lr0.8"),
    "finetune": ("fedavg-lr1.6", "fedavg-lr0.4"),
    "mrmtl": ("mrmtl-lr1.6-lam0.01", "mrmtl-lr0.2-lam0.01"),
    "perfedavg": ("perfedavg-pa3.2-pb6.4", "perfedavg-pa0.4-pb0.8"),  # provisional until Q48m
    "ifca": ("ifca-lr3.2", "ifca-lr1.6"),
    "fedavg": ("fedavg-lr6.4", "fedavg-lr1.6"),
}
ACS_TAIL_CHECK = "local-lr0.8"  # local at the runner-up rate: 0.1 below the pick on seed-0 val mean, stronger tail


def clip_label(label: str) -> str:
    head, rest = label.split("-", 1)
    return f"{head}-clip-{rest}"


def section_acs_final(seeds=(0, 1, 2)):
    say("\n== L. ACSIncome final rerun at the tuned settings (stage B4, queue Q50a-d; private runs delta 1e-6) ==")
    say("(eps 8 / 2 / 0.5 and clipping only at the eps-2 pick, no DP at the no-DP pick; mean / worst-10% of client test "
        "accuracy, mean +- SD over seeds, n = seeds; 'local 0.8' = local-only training at its runner-up rate)")
    conds = (("no DP", 1, "inf", ""), ("clip only", 0, "inf", "clip"), ("eps 8", 0, "8", "d"), ("eps 2", 0, "2", "d"),
             ("eps 0.5", 0, "0.5", "d"))
    rows = dict(ACS_FINAL, local_tail=(ACS_TAIL_CHECK, None))
    names = dict(NAMES, local_tail="Local 0.8")
    A = {}
    for key, labs in rows.items():
        view = "local" if key == "local_tail" else key
        A[key] = {}
        for cond, i, eps, kind in conds:
            if labs[i] is None:
                continue
            lab = clip_label(labs[i]) if kind == "clip" else labs[i] + ("-d1e-06" if kind == "d" else "")
            A[key][cond] = {s: a for s in seeds if (a := client_accs("acsincome", lab, eps, view, s)) is not None}
        cells = []
        for cond, *_ in conds:
            runs = A[key].get(cond, {})
            if runs:
                m = [a.mean() for a in runs.values()]
                w = [worst(a, 0.1) for a in runs.values()]
                sd = (lambda x: f"+-{np.std(x, ddof=1):.1f}") if len(m) > 1 else (lambda x: "")
                cells.append(f"{cond} {np.mean(m):.1f}{sd(m)}/{np.mean(w):.1f}{sd(w)} (n={len(m)})")
        say(f"{names[key]:<12} [{labs[0]} | no DP {labs[1]}] " + "  ".join(cells))
    say("-- cost of DP at eps 2 (mean accuracy, averaged over seeds): total = no DP - eps 2; clipping = no DP - clip only;"
        " noise = clip only - eps 2")
    for key in rows:
        mm = {c: np.mean([a.mean() for a in r.values()]) for c, r in A[key].items() if r}
        if all(c in mm for c in ("no DP", "clip only", "eps 2")):
            say(f"   {names[key]:<12} total {mm['no DP'] - mm['eps 2']:+.1f}  clipping {mm['no DP'] - mm['clip only']:+.1f}"
                f"  noise {mm['clip only'] - mm['eps 2']:+.1f}")
    for ref in ("local", "local_tail"):
        say(f"-- minus {names[ref]}, paired by seed: mean / worst-10% difference [95% CI], seeds ahead on worst-10%")
        for key in rows:
            if key in ("local", "local_tail"):
                continue
            cells = []
            for cond, *_ in conds:
                if cond == "clip only" or cond not in A[key] or cond not in A[ref]:
                    continue
                common = sorted(set(A[key][cond]) & set(A[ref][cond]))
                if not common:
                    continue
                dm = [A[key][cond][s].mean() - A[ref][cond][s].mean() for s in common]
                dw = [worst(A[key][cond][s], 0.1) - worst(A[ref][cond][s], 0.1) for s in common]
                (mm_, hm, _), (mw, hw, _) = paired_t(dm), paired_t(dw)
                ci = lambda m, h: f"{m:+.1f}" + ("" if math.isnan(h) else f" [{m - h:+.1f},{m + h:+.1f}]")
                cells.append(f"{cond}: {ci(mm_, hm)} / {ci(mw, hw)} {sum(d > 0 for d in dw)}/{len(dw)}")
            if cells:
                say(f"   {names[key]:<12} " + " | ".join(cells))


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
                         PICKS_24NOV)
    sel = pd.read_csv(RESULTS / "wp1_selection.csv")
    section_tuned_family("K. Tuned comparison at the current picks (results/wp1_selection.csv; CIFAR-10, eps 2)",
                         {x.view: pick_label(x) for _, x in sel[sel.picked].iterrows()})
    section_acs_final()
    (RESULTS / "journal_facts.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
