"""Overview diagram for the README: python scripts/overview.py -> docs/images/overview.png

Same drawing helpers and colours as scripts/architecture.py (the course paper's Fig. 1), updated to the journal
version: three datasets, seven mechanisms (each tuned on validation data) and the LiRA audit.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architecture import (BLUE, BLUE_BG, GREEN, GREEN_BG, GREY_BG, INK2, ORANGE, ORANGE_BG,  # noqa: E402
                          arrow, box, height, plt)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"


def main():
    W, H = 7.16, 4.0
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # data partition band
    box(ax, 0.05, 3.95, W - 0.1, "Data partition (fixed for every run)",
        ["CIFAR-10: Dirichlet(α = 0.3) label skew → 20 clients   ·   ACSIncome 2018: one client per US state → 51 clients",
         "UCI Adult: one client per occupation → 12 clients   ·   every client splits its data 70 / 10 / 20 (train / val / test)"],
        face=GREY_BG)

    top = 3.22
    # client column
    cx, cw = 0.05, 2.5
    ix, iw = cx + 0.12, cw - 0.24
    box(ax, cx, top, cw, "Client k  (× K, every round)", edge=BLUE, face=BLUE_BG, title_color=BLUE,
        lw=1.4, h=top - 0.08)
    y = box(ax, ix, top - 0.34, iw, "Private data Dₖ", ["records never leave the client"])
    y_dp_top = y - 0.12
    y = box(ax, ix, y_dp_top, iw, "DP-SGD step (Opacus)",
            ["Poisson batch, sampling rate q = 0.03", "clip each example's gradient to C = 1",
             "add Gaussian noise N(0, σ²C²)", "same queries for every client"])
    y_dp_bottom = y
    y_pm_top = y - 0.12
    y = box(ax, ix, y_pm_top, iw, "Personalisation mechanism",
            ["★ the only variable under study ★", "FedPer · MR-MTL · Fine-tuning", "IFCA · Per-FedAvg",
             "baselines: DP-FedAvg · Local only", "each one tuned on validation data"],
            edge=ORANGE, face=ORANGE_BG, title_color=ORANGE, lw=1.5)
    y_pm_mid = (y_pm_top + y) / 2
    arrow(ax, (ix + iw / 2, y_dp_top + 0.12), (ix + iw / 2, y_dp_top))
    arrow(ax, (ix + iw / 2, y_dp_bottom), (ix + iw / 2, y_pm_top))

    # server column
    sx, sw = 3.33, 1.98
    s_inner = [("Aggregation", ["data-weighted mean of", "the shared parameters", "(IFCA: one per cluster)"]),
               ("Privacy accountant", ["Rényi DP over all queries", "σ calibrated per run", "→ same (ε, δ) for all"])]
    s_h = 0.34 + sum(height(len(lines)) for _, lines in s_inner) + 0.12 * (len(s_inner) - 1) + 0.12
    box(ax, sx, top, sw, "Server", edge=GREEN, face=GREEN_BG, title_color=GREEN, lw=1.4, h=s_h)
    y = top - 0.34
    for title, lines in s_inner:
        y = box(ax, sx + 0.1, y, sw - 0.2, title, lines) - 0.12

    # evaluation column
    ex, ew = 5.55, W - 5.55 - 0.05
    box(ax, ex, top, ew, "Evaluation", face=GREY_BG, lw=1.2, h=top - 0.08)
    y = top - 0.34
    for title, lines in [("Utility", ["mean client accuracy", "gain over local only"]),
                         ("Fairness", ["worst-10% · worst-25%", "Jain · DP / EO gaps"]),
                         ("Privacy", ["ε, δ (RDP accountant)", "LiRA membership audit"]),
                         ("Cost", ["MB / round · s / round", "peak GPU memory"])]:
        y = box(ax, ex + 0.1, y, ew - 0.2, title, lines) - 0.1

    # exchanges between client and server
    up_y, down_y = top - 0.95, top - 1.75
    arrow(ax, (cx + cw, up_y), (sx, up_y + 0.12), BLUE, "noised\nupdate", ((cx + cw + sx) / 2, up_y + 0.33))
    arrow(ax, (sx, down_y), (cx + cw, down_y - 0.12), GREEN, "new\nmodel(s)", ((cx + cw + sx) / 2, down_y - 0.36))
    # personalised models to evaluation
    arrow(ax, (ix + iw, y_pm_mid), (ex, y_pm_mid), INK2, "per-client test accuracy, paired by seed",
          ((ix + iw + ex) / 2, y_pm_mid - 0.16))

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "overview.png", dpi=250, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT / 'overview.png'}")


if __name__ == "__main__":
    main()
