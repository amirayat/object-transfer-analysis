"""Navigation page for the two dashboards. Each link opens in a new browser tab.

Run with:  .venv/bin/streamlit run src/dashboard/launcher_app.py --server.port 8505
Both dashboards must already be running: comparison on 8503, live analysis on 8504.
"""

import streamlit as st

COMPARISON_URL = "http://localhost:8503"
LIVE_URL = "http://localhost:8504"

st.set_page_config(page_title="Object transfer dashboards", layout="centered")
st.title("Object transfer dashboards")
st.write("Choose a dashboard. Each opens in a new tab.")
st.link_button("Open comparison dashboard (development results)", COMPARISON_URL, width="stretch")
st.link_button("Open live analysis (upload a clip)", LIVE_URL, type="primary", width="stretch")
st.caption("Comparison: frozen development results only (11 recordings). Live analysis: runs Config A on an uploaded "
           "clip of up to 60 seconds. Results from uploads have no ground truth.")
