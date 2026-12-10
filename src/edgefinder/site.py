"""Static project page for GitHub Pages: results, figures and today's ranked markets.

    python -m edgefinder.site            # writes _site/
    python -m http.server -d _site       # preview locally

Rebuilt by .github/workflows/pages.yml after every live snapshot, so the market table follows
the latest frozen predictions. Figures come from report/figures (python -m edgefinder.eval.figures).
"""

from __future__ import annotations

import html
import json
import logging
import shutil

import pandas as pd

from edgefinder.config import load_config, repo_path

log = logging.getLogger(__name__)
REPO = "https://github.com/hritsh/edgefinder"
OUT = "_site"
ICON = (
    "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'>"
    "<rect width='16' height='16' rx='3' fill='%23257de0'/></svg>"
)
TOP_N = 30

CSS = """
:root { --bg:#ffffff; --card:#f6f6f4; --ink:#191919; --ink2:#5f5f5f; --line:#e4e4e0;
        --up:#1f6fd1; --down:#c4561f; --accent:#257de0; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { --bg:#151515; --card:#202020; --ink:#efefef; --ink2:#a3a3a3;
        --line:#333; --up:#5aa2f0; --down:#ef8a55; --accent:#4b97ec; } }
:root[data-theme="dark"] { --bg:#151515; --card:#202020; --ink:#efefef; --ink2:#a3a3a3;
        --line:#333; --up:#5aa2f0; --down:#ef8a55; --accent:#4b97ec; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font:16px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
main { max-width:960px; margin:0 auto; padding:40px 16px 64px; }
h1 { font-size:2.2rem; margin:0 0 4px; letter-spacing:-0.02em; }
h2 { font-size:1.3rem; margin:48px 0 12px; }
p, li { color:var(--ink); }
.sub { color:var(--ink2); margin:0 0 16px; }
a { color:var(--accent); }
.links a { margin-right:16px; white-space:nowrap; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:12px;
         margin:24px 0; }
.tile { background:var(--card); border-radius:12px; padding:16px; }
.tile b { display:block; font-size:1.7rem; letter-spacing:-0.02em; }
.tile span { color:var(--ink2); font-size:0.9rem; }
figure { margin:16px 0 24px; background:#fff; border-radius:12px; padding:12px; }
figure img { width:100%; height:auto; display:block; }
figure.small { max-width:520px; }
figcaption { color:#5f5f5f; font-size:0.9rem; margin-top:8px; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:0.92rem; }
th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--line);
         vertical-align:top; }
th { color:var(--ink2); font-weight:600; }
td.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.up { color:var(--up); font-weight:600; } .down { color:var(--down); font-weight:600; }
.note { color:var(--ink2); font-size:0.9rem; }
footer { margin-top:56px; color:var(--ink2); font-size:0.9rem; }
"""


def _fmt(x: float, digits: int = 4) -> str:
    return f"{x:+.{digits}f}"


def _test_row() -> pd.Series:
    df = pd.read_csv(repo_path("results/test/summary.csv")).set_index("model")
    return df.loc["gbm_residual+price_now+path+activity+type"]


def _market_table(cfg) -> tuple[str, str, str]:
    version = json.loads(repo_path("artifacts/gbm_residual.json").read_text())["version"]
    pred_dir = repo_path(cfg["live"]["predictions_dir"]) / version
    files = sorted(pred_dir.glob("*.parquet"))
    if not files:
        return "<p class='note'>No live predictions yet.</p>", version, "n/a"
    latest = files[-1]
    preds = pd.read_parquet(latest)
    snap_path = repo_path(cfg["live"]["snapshot_dir"]) / latest.name
    if snap_path.exists():
        slugs = pd.read_parquet(snap_path, columns=["market_id", "slug"])
        preds = preds.merge(slugs, on="market_id", how="left")
    preds = preds[preds["end_date"] > pd.Timestamp.now(tz="UTC")]
    preds = preds.reindex(preds["edge"].abs().sort_values(ascending=False).index).head(TOP_N)
    rows = []
    for r in preds.itertuples(index=False):
        q = html.escape(r.question)
        slug = getattr(r, "slug", None)
        if isinstance(slug, str) and slug:
            q = f'<a href="https://polymarket.com/market/{html.escape(slug)}">{q}</a>'
        cls = "up" if r.edge > 0 else "down"
        rows.append(
            f"<tr><td>{q}</td><td>{html.escape(str(r.category))}</td>"
            f"<td class='num'>{r.snapshot_price:.3f}</td><td class='num'>{r.model_prob:.3f}</td>"
            f"<td class='num {cls}'>{_fmt(r.edge, 3)}</td>"
            f"<td class='num'>{r.end_date:%b %d %H:%M}</td></tr>"
        )
    table = (
        "<div class='scroll'><table><thead><tr><th>Market</th><th>Category</th>"
        "<th class='num'>Price</th><th class='num'>Model</th><th class='num'>Edge</th>"
        "<th class='num'>Closes (UTC)</th></tr></thead><tbody>" + "".join(rows)
        + "</tbody></table></div>"
    )
    return table, version, latest.stem


def _live_counts(cfg) -> tuple[int, int]:
    snaps = len(list(repo_path(cfg["live"]["snapshot_dir"]).glob("*.parquet")))
    out = repo_path(cfg["live"]["outcomes_path"])
    resolved = 0
    if out.exists():
        resolved = int(pd.read_parquet(out, columns=["status"])["status"].eq("resolved").sum())
    return snaps, resolved


def build(cfg) -> None:
    out = repo_path(OUT)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(repo_path("report/figures"), out / "figures")
    test = _test_row()
    table, version, snap_day = _market_table(cfg)
    snaps, resolved = _live_counts(cfg)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Edge Finder</title>
<meta name="description" content="Can a model beat Polymarket prices? CS 441 final project, UIUC.">
<link rel="icon" href="{ICON}">
<style>{CSS}</style></head>
<body><main>
<h1>Edge Finder</h1>
<p class="sub">Can a model beat prediction-market prices? CS 441 Applied Machine Learning,
UIUC, Fall 2026. Hritish Mahajan, Jatin Hyanki, Kailash Kalaiselvan, Dheeraj Mallikarjun.</p>
<p class="links"><a href="{REPO}">Code</a><a href="{REPO}/tree/main/data/live">Live data</a>
<a href="{REPO}/tree/main/results">All results</a><a href="{REPO}/tree/main/report">Report</a></p>

<p>For a yes/no market on <a href="https://polymarket.com">Polymarket</a>, we predict the
probability that it resolves YES, 7 days, 3 days or 24 hours before it closes. The model starts
from the market's own price and learns a small correction from the price history and the kind
of market it is. The difference between our probability and the price is the "edge".</p>

<div class="tiles">
  <div class="tile"><b>{_fmt(test['brier_diff'])}</b><span>Brier vs market on our held-out
  test set, 95% CI [{_fmt(test['ci_low'])}, {_fmt(test['ci_high'])}], p = 0.001</span></div>
  <div class="tile"><b>{int(test['n']):,}</b><span>test predictions on
  {int(test['n_events']):,} events that closed after Sep 26, 2026</span></div>
  <div class="tile"><b>{snaps}</b><span>daily snapshots collected live by a GitHub Action,
  {resolved:,} markets resolved so far</span></div>
</div>

<h2>Results</h2>
<p>The model beats the market price on historical data it never saw. It roughly ties on Kalshi,
a platform it was never trained on. Live, it does slightly worse: most of that gap is one kind of
soccer market ("Exact Score: Any Other Score?") that barely existed before our test period.</p>
<figure><img src="figures/where_it_holds.png" alt="Brier difference versus price for five
test conditions"><figcaption>Brier score minus the price's, with 95% event-bootstrap confidence
intervals. Blue: significantly better than the price. Orange: significantly worse. Gray: no
significant difference.</figcaption></figure>
<figure><img src="figures/test_models.png" alt="Brier difference versus market for every
model on test set 1"><figcaption>Every model on test set 1. Adding the market-type feature
gives the largest single gain; adding the question text does not help.</figcaption></figure>
<figure><img src="figures/market_types.png" alt="Brier difference by market type">
<figcaption>Gains by market type (test set 1). Most of the improvement comes from soccer
exact-score, over/under and draw markets.</figcaption></figure>
<figure class="small"><img src="figures/calibration.png" alt="Calibration curves on the test set">
<figcaption>Calibration on test set 1.</figcaption></figure>

<h2>Biggest disagreements right now</h2>
<p class="note">Model {html.escape(version)}, snapshot {snap_day}, markets still open. Positive
edge means the model thinks YES is underpriced. This is a class project, not betting advice:
live, the model has not beaten the market after costs.</p>
{table}

<h2>Data</h2>
<ul>
<li><b>Training and test set 1:</b> 143,691 resolved Polymarket markets pulled from the public
Gamma and Data APIs, turned into 392,040 point-in-time rows. Split by event and by time: train
before Jul 26, validation to Sep 26, test after. Raw pulls are large, so they are not in the repo;
<code>python -m edgefinder.data.pull_history</code> rebuilds them.</li>
<li><b>Live test set 2:</b> <a href="{REPO}/tree/main/data/live/snapshots">daily snapshots</a>,
<a href="{REPO}/tree/main/data/live/predictions">frozen predictions</a> and
<a href="{REPO}/blob/main/data/live/outcomes.parquet">outcomes</a>, committed by the Action.</li>
<li><b>Kalshi cross-platform test:</b>
<a href="{REPO}/blob/main/data/kalshi/dataset.parquet">575 resolved markets</a> from Kalshi's
public API.</li>
</ul>

<footer>Updated automatically after each snapshot. Source: <a href="{REPO}">{REPO}</a></footer>
</main></body></html>
"""
    (out / "index.html").write_text(page)
    (out / ".nojekyll").write_text("")
    log.info("wrote %s (model %s, snapshot %s)", out / "index.html", version, snap_day)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(load_config())


if __name__ == "__main__":
    main()
