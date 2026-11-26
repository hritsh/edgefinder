"""Edge Finder dashboard: ranked mispriced markets from the latest live predictions.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "data" / "live" / "predictions"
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
in_range = open_now[open_now["in_eval_range"]]

threshold = st.sidebar.slider("Flag when |edge| exceeds", 0.0, 0.3, 0.05, 0.01)
categories = st.sidebar.multiselect("Category", sorted(latest["category"].unique()))
only_range = st.sidebar.checkbox(
    "Only markets closing within the model's horizon (12h-8d)", value=True
)

outcomes = pd.read_parquet(OUTCOMES) if OUTCOMES.exists() else pd.DataFrame()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Open markets scanned", f"{len(open_now):,}")
c2.metric("Flagged", f"{(in_range['edge'].abs() > threshold).sum():,}")
c3.metric("Live-test markets resolved", f"{len(outcomes):,}")
c4.metric("Snapshot", files[-1].stem)

view = in_range if only_range else open_now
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
    use_container_width=True,
    hide_index=True,
    height=500,
)
st.caption("Green: model thinks YES is underpriced. Red: overpriced.")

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
