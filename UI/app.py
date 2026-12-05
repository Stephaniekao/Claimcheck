"""ClaimCheck interface. Two pages, switched from the top bar:

  Check an answer   views/assistant.py   what a stakeholder (analyst, investor) sees
  Review workbench  views/workbench.py   for the team and the user test

    cd UI && ../.venv/bin/streamlit run app.py

Run it from UI/ so the theme in UI/.streamlit/config.toml is used. All logic
lives in claimcheck_ui/engine.py; the pages only draw it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="ClaimCheck", page_icon=":material/fact_check:", layout="wide")

st.navigation([
    st.Page("views/assistant.py", title="Check an answer", icon=":material/verified_user:", default=True),
    st.Page("views/workbench.py", title="Review workbench", icon=":material/rule:"),
], position="top").run()
