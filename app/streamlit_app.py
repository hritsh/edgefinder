"""Edge Finder dashboard: ranked mispriced markets from the latest live predictions.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from edgefinder.features.question_type import market_type
from edgefinder.live.explain import contributions, top_reasons
from edgefinder.models import train

ROOT = Path(__file__).resolve().parents[1]
# Show the predictions of the model version currently deployed.
VERSION = json.loads((ROOT / "artifacts" / "gbm_residual.json").read_text()).get("version", "v1")
PRED_DIR = ROOT / "data" / "live" / "predictions" / VERSION
OUTCOMES = ROOT / "data" / "live" / "outcomes.parquet"
RESULTS = ROOT / "results"

st.set_page_config(page_title="Edge Finder", layout="wide")
st.title("Edge Finder")
st.caption("Where our model disagrees most with Polymarket prices. CS 441, UIUC, Fall 2026.")

files = sorted(PRED_DIR.glob("*.parquet"))
if not files:
    st.warning("No predictions yet. Run `python -m edgefinder.live.predict`.")
    st.stop()
latest = pd.read_parquet(files[-1])
open_now = latest[latest["end_date"] > pd.Timestamp.now(tz="UTC")]

threshold = st.sidebar.slider("Flag when |edge| exceeds", 0.0, 0.3, 0.05, 0.01)
categories = st.sidebar.multiselect("Category", sorted(latest["category"].unique()))

outcomes = pd.read_parquet(OUTCOMES) if OUTCOMES.exists() else pd.DataFrame()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Open markets scored (closing in 12h-8d)", f"{len(open_now):,}")
c2.metric("Flagged", f"{(open_now['edge'].abs() > threshold).sum():,}")
resolved = outcomes.get("status", pd.Series(dtype=str)).eq("resolved").sum()
c3.metric("Live-test markets resolved", f"{resolved:,}")
c4.metric(f"Snapshot (model {VERSION})", files[-1].stem)

view = open_now
if categories:
    view = view[view["category"].isin(categories)]
view = view.assign(abs_edge=view["edge"].abs()).sort_values("abs_edge", ascending=False)
table = view[["question", "category", "snapshot_price", "model_prob", "edge", "hours_to_close"]]
table = table.rename(columns={"snapshot_price": "price", "hours_to_close": "hours to close"})

st.subheader("Most mispriced markets")
st.dataframe(
    table.style.format(
        {"price": "{:.3f}", "model_prob": "{:.3f}", "edge": "{:+.3f}", "hours to close": "{:.0f}"}
    ).map(lambda e: f"color: {'green' if e > 0 else 'red'}", subset=["edge"]),
    width="stretch",
    hide_index=True,
    height=500,
)
st.caption("Green: model thinks YES is underpriced. Red: overpriced.")


@st.cache_resource
def load_model():
    return train.load()


@st.cache_data
def load_history(paths: tuple[str, ...]) -> pd.DataFrame:
    cols = ["snapshot_ts", "market_id", "snapshot_price", "model_prob"]
    return pd.concat((pd.read_parquet(p, columns=cols) for p in paths), ignore_index=True)


st.subheader("Why does the model disagree?")
if view.empty:
    st.info("No open markets match the current filters.")
else:
    picks = view.head(100)
    labels = {
        r.market_id: f"{r.edge:+.3f}  {r.question}" for r in picks.itertuples(index=False)
    }
    market_id = st.selectbox(
        "Market (sorted by |edge|)", list(labels), format_func=labels.__getitem__
    )
    row = picks[picks["market_id"] == market_id].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Market price", f"{row['snapshot_price']:.3f}")
    m2.metric("Model probability", f"{row['model_prob']:.3f}")
    m3.metric("Edge", f"{row['edge']:+.3f}")
    m4.metric("Market type", market_type(row["question"]))

    chart_col, why_col = st.columns(2)
    hist = load_history(tuple(str(f) for f in files))
    hist = hist[hist["market_id"] == market_id].sort_values("snapshot_ts")
    chart_col.markdown("**Price vs model, by daily snapshot**")
    chart_col.line_chart(
        hist.set_index("snapshot_ts")[["snapshot_price", "model_prob"]].rename(
            columns={"snapshot_price": "market price", "model_prob": "model"}
        ),
        y_label="P(YES)",
    )
    if not outcomes.empty:
        res = outcomes[outcomes["market_id"].astype(str) == str(market_id)]
        if not res.empty and res["status"].iloc[0] == "resolved":
            chart_col.caption(f"Resolved {'YES' if res['outcome'].iloc[0] == 1 else 'NO'}.")

    model = load_model()
    contrib = contributions(model, picks[picks["market_id"] == market_id])
    reasons = top_reasons(contrib.iloc[0], row, k=6)
    why_col.markdown("**Biggest pushes away from the market price**")
    why_col.bar_chart(
        reasons.set_index("feature")["push (log-odds)"], horizontal=True, x_label="log-odds"
    )
    why_col.dataframe(
        reasons.style.format({"push (log-odds)": "{:+.3f}"}), hide_index=True, width="stretch"
    )
    why_col.caption(
        "Per-feature contributions from LightGBM (pred_contrib, i.e. tree SHAP), on top of the "
        "market's own log-odds. Positive pushes towards YES."
    )

left, right = st.columns(2)
for col, split in ((left, "val"), (right, "test")):
    plot = RESULTS / split / "calibration.png"
    if plot.exists():
        col.subheader(f"Calibration ({split} set)")
        col.image(str(plot))
live_md = RESULTS / "live" / "summary.md"
if live_md.exists():
    st.subheader("Live forward test")
    st.markdown(live_md.read_text().split("\n", 2)[-1])
