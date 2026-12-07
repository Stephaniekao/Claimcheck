"""ClaimCheck interface. Four pages, switched from the top bar:

  Ask               views/chat.py        chat: ask about a document, answer with citations, each statement checked
  Check an answer   views/assistant.py   what a stakeholder (analyst, investor) sees
  Review workbench  views/workbench.py   for the team and the user test
  Walkthrough       views/walkthrough.py run a volunteer through Data/Walkthrough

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
    st.Page("views/chat.py", title="Ask", icon=":material/forum:", default=True),
    st.Page("views/assistant.py", title="Check an answer", icon=":material/verified_user:"),
    st.Page("views/workbench.py", title="Review workbench", icon=":material/rule:"),
    st.Page("views/walkthrough.py", title="Walkthrough", icon=":material/groups:"),
], position="top").run()
