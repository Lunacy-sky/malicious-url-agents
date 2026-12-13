"""Graphical user interface:  streamlit run app.py"""
# [PDF 2.7] GUI'nin üç ekranı (Streamlit, web tabanlı). Çalıştırma:  .venv\Scripts\python -m streamlit run app.py
#   Ekran 1 - Dataset Manager                  -> gui/dataset_manager.py
#   Ekran 2 - Workflow Runner & Agent Monitor  -> gui/workflow_runner.py  (açılışta varsayılan ekran)
#   Ekran 3 - Results & Analysis               -> gui/results_analysis.py
# [TR] Üç ekran aynı Session nesnesini paylaşır (gui/shared.py).
# [TR] Bir .py dosyası değişirse: terminalde Ctrl+C ve uygulamayı yeniden başlat. config.yaml değişirse: "New session".
import streamlit as st

st.set_page_config(page_title="Malicious URL Agents", page_icon=":material/travel_explore:", layout="wide")

st.navigation([
    st.Page("gui/dataset_manager.py", title="Dataset Manager", icon=":material/table_view:"),
    st.Page("gui/workflow_runner.py", title="Workflow Runner & Agent Monitor", icon=":material/smart_toy:", default=True),
    st.Page("gui/results_analysis.py", title="Results & Analysis", icon=":material/bar_chart:"),
], position="top").run()
