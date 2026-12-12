"""Figures for the report, slides and project site, drawn from the saved results.

    python -m edgefinder.eval.figures   # writes report/figures/*.png

Reads results/{val,test,kalshi,live}; trains nothing. The live numbers are recomputed from
data/live with the same cohort rules as eval/live_eval.py.
"""

from __future__ import annotations

import logging
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from edgefinder.config import load_config, repo_path  # noqa: E402
from edgefinder.eval.live_eval import load_predictions  # noqa: E402
from edgefinder.eval.metrics import bootstrap_diff  # noqa: E402

log = logging.getLogger(__name__)
OUT = "report/figures"
CHOSEN = "gbm_residual+price_now+path+activity+type"

BETTER = "#257de0"  # model beats market
WORSE = "#f47230"  # model loses to market
NEUTRAL = "#9a9a9a"  # not significant
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

LABELS = {
    "logreg": "Logistic recalibration",
    "gbm_residual+price_now": "Residual GBM: price only",
    "gbm_residual+price_now+path": "+ price path",
    "gbm_residual+price_now+path+activity": "+ activity",
    CHOSEN: "+ market type (chosen, v2)",
    "gbm_residual+price_now+path+activity+type+market": "+ market info",
    "gbm_scratch+all": "GBM from scratch (all features)",
    "gbm_residual+price_now+path+activity+type+text4": "v2 + question text (GBM)",
    "mlp_residual+price_now+path+activity+type": "Residual MLP",
    "mlp_residual+price_now+path+activity+type+text": "Residual MLP + question text",
}


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK, linewidth=1)


def _color(lo: float, hi: float) -> str:
    if hi < 0:
        return BETTER
    if lo > 0:
        return WORSE
    return NEUTRAL


def _diff_bars(ax, labels, diff, lo, hi, bold=()) -> None:
    y = np.arange(len(labels))[::-1]
    colors = [_color(a, b) for a, b in zip(lo, hi, strict=True)]
    ax.barh(y, diff, color=colors, height=0.6)
    ax.errorbar(diff, y, xerr=[np.subtract(diff, lo), np.subtract(hi, diff)], fmt="none",
                ecolor=INK, elinewidth=1, capsize=3)
    ax.set_yticks(y, labels, color=INK)
    for tick, label in zip(ax.get_yticklabels(), labels, strict=True):
        if label in bold:
            tick.set_fontweight("bold")
    _style(ax)


def test_models(out) -> None:
    df = pd.read_csv(repo_path("results/test/summary.csv")).dropna(subset=["brier_diff"])
    df = df[df["model"].isin(LABELS)]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    labels = [LABELS[m] for m in df["model"]]
    _diff_bars(ax, labels, df["brier_diff"] * 1000, df["ci_low"] * 1000, df["ci_high"] * 1000,
               bold=(LABELS[CHOSEN],))
    ax.set_xlabel("Brier score minus market's (×10⁻³), 95% event-bootstrap CI.  Left = better",
                  color=INK2)
    ax.set_title("Test set 1 (94,294 rows, 10,336 events)", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "test_models.png")
    plt.close(fig)


def market_types(out) -> None:
    df = pd.read_csv(repo_path("results/test/by_market_type.csv"))
    piv = df.pivot(index="market_type", columns="model", values="brier")
    n = df[df["model"] == "market"].set_index("market_type")["n"]
    diff = (piv[CHOSEN] - piv["market"]) * 1000
    keep = n[n >= 400].index
    diff = diff[keep].sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    y = np.arange(len(diff))[::-1]
    ax.barh(y, diff, color=[BETTER if d < 0 else WORSE for d in diff], height=0.6)
    ax.set_yticks(y, [f"{t.replace('_', ' ')}  (n={n[t]:,})" for t in diff.index], color=INK)
    _style(ax)
    ax.set_xlabel("Brier score minus market's (×10⁻³), test set.  Left = better", color=INK2)
    ax.set_title("Where the gain comes from: market type", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "market_types.png")
    plt.close(fig)


def _kalshi_row() -> tuple[float, float, float]:
    text = repo_path("results/kalshi/summary.md").read_text()
    line = next(ln for ln in text.splitlines() if ln.startswith("| gbm_residual"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    return float(cells[5]), float(cells[6]), float(cells[7])


def _val_test(split: str) -> tuple[float, float, float]:
    row = pd.read_csv(repo_path(f"results/{split}/summary.csv")).set_index("model").loc[CHOSEN]
    return row["brier_diff"], row["ci_low"], row["ci_high"]


def _live(cfg, version: str, cohort: str) -> tuple[float, float, float, int]:
    df = load_predictions(cfg, version)
    df = df[(df["cohort"] == cohort) & (df["status"] == "resolved")
            & (df["resolved_at"] > df["snapshot_ts"])].copy()
    df["label"] = df["outcome"].astype(int)
    b = bootstrap_diff(df, df["model_prob"].to_numpy(float), df["snapshot_price"].to_numpy(float),
                       n_boot=cfg["eval"]["n_boot"])
    return b["brier_diff"], b["ci_low"], b["ci_high"], len(df)


def where_it_holds(out, cfg) -> None:
    rows = [("Validation (Polymarket)", *_val_test("val")),
            ("Test set 1 (Polymarket)", *_val_test("test")),
            ("Kalshi, never trained on", *_kalshi_row())]
    d, lo, hi, n = _live(cfg, "v2", "Prospective")
    rows.append((f"Live, saved same day (n={n:,})", d, lo, hi))
    d, lo, hi, n = _live(cfg, "v2-deploy", "Backfilled")
    rows.append((f"Live, refit on all data (n={n:,})", d, lo, hi))
    labels, diff, low, high = zip(*rows, strict=True)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    _diff_bars(ax, list(labels), np.array(diff) * 1000, np.array(low) * 1000,
               np.array(high) * 1000)
    ax.set_xlabel("v2 Brier score minus the price's (×10⁻³), 95% CI.  Left = better", color=INK2)
    ax.set_title("Same model, five test conditions", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "where_it_holds.png")
    plt.close(fig)
    log.info("where_it_holds: %s", rows)


def pipeline(out) -> None:
    steps = [
        ("Polymarket APIs", "Gamma metadata\n+ price history"),
        ("Point-in-time rows", "features from data\nbefore T only"),
        ("Residual GBM", "starts at logit(price),\nlearns a correction"),
        ("P(YES)", "edge = P − price"),
    ]
    fig, ax = plt.subplots(figsize=(10, 2.4), dpi=200)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 2.4)
    ax.axis("off")
    w, gap = 2.2, 0.42
    for i, (head, body) in enumerate(steps):
        x = 0.2 + i * (w + gap)
        color = BETTER if i == 2 else "#f2f2f2"
        ink = "white" if i == 2 else INK
        ax.add_patch(matplotlib.patches.FancyBboxPatch(
            (x, 0.35), w, 1.7, boxstyle="round,pad=0.02,rounding_size=0.12", fc=color,
            ec="none"))
        ax.text(x + w / 2, 1.6, head, ha="center", va="center", fontsize=10.5,
                fontweight="bold", color=ink)
        ax.text(x + w / 2, 0.9, body, ha="center", va="center", fontsize=9, color=ink)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.05, 1.2), xytext=(x + w + 0.05, 1.2),
                        arrowprops={"arrowstyle": "-|>", "color": INK2})
    fig.savefig(out / "pipeline.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    cfg = load_config()
    out = repo_path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    test_models(out)
    market_types(out)
    where_it_holds(out, cfg)
    pipeline(out)
    shutil.copy(repo_path("results/test/calibration.png"), out / "calibration.png")
    log.info("wrote figures to %s", out)


if __name__ == "__main__":
    main()

