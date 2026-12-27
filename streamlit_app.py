"""Premier League prediction platform. Start with: streamlit run streamlit_app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import data, ui  # noqa: E402

st.set_page_config(page_title="Premier League Predictor", page_icon="⚽", layout="wide", initial_sidebar_state="collapsed")
st.markdown(ui.CSS, unsafe_allow_html=True)

if not data.ready():
    st.title("Premier League Predictor")
    st.info("The data and models have not been built yet. Run `python -m epl setup` (two to three minutes), then reload this page.")
    st.stop()

V = Path("app/views")
st.navigation([
    st.Page(V / "overview.py", title="Overview", icon=":material/stadium:", default=True),
    st.Page(V / "predictor.py", title="Match Predictor", icon=":material/sports_soccer:"),
    st.Page(V / "teams.py", title="Team Intelligence", icon=":material/shield:"),
    st.Page(V / "performance.py", title="Model Performance", icon=":material/monitoring:"),
    st.Page(V / "history.py", title="Prediction History", icon=":material/history:"),
], position="top").run()
