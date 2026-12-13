"""Graphical user interface:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Malicious URL Agents", page_icon=":material/travel_explore:", layout="wide")

st.navigation([
    st.Page("gui/dataset_manager.py", title="Dataset Manager", icon=":material/table_view:"),
    st.Page("gui/workflow_runner.py", title="Workflow Runner & Agent Monitor", icon=":material/smart_toy:", default=True),
    st.Page("gui/results_analysis.py", title="Results & Analysis", icon=":material/bar_chart:"),
], position="top").run()
