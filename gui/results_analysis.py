"""Screen 3 - Results & Analysis: the three algorithms side by side."""
# [PDF 2.7 Ekran 3] Gereksinim -> bu dosyadaki karşılığı:
#   "side-by-side evaluation measures (quality, runtime)" -> "Comparison" tablosu (skorlar + süre + bellek)
#   "output examples (predictions ...)"                  -> "Output examples": tahminler, ağacın ilk seviyeleri,
#                                                            özellik önemleri, Naive Bayes sınıf ortalamaları
#   "charts and comparison tables"                       -> skor çubukları, sınıf başına F1, karışıklık matrisleri,
#                                                            süre ve bellek grafikleri, McNemar ve çapraz doğrulama
#   "Export results and plots"                           -> export_button: CSV tablolar + PNG grafikler tek ZIP
# [TR] "Last workflow run" sekmesi: son iş akışının sonucu (workspace/5_execution.json + 6_evaluation.json).
# [TR] "Performance experiments" sekmesi: PDF 4'teki deneyler (experiments/results/*.csv, LLM'siz çalıştırılır).
# [TR] Buradaki tüm sayılar doğrudan araçların dosyalarından okunur; LLM'in yazdığı metinden DEĞİL.
import io
import zipfile

import joblib
import pandas as pd
import streamlit as st
from sklearn.tree import export_text

from gui.shared import get_session
from urlagents import charts
from urlagents.config import ALGORITHMS, LABELS, ROOT

ws = get_session().ws
EXPERIMENTS = ROOT / "experiments" / "results"
SCORES = {"accuracy": "Accuracy", "macro_precision": "Macro precision", "macro_recall": "Macro recall",
          "macro_f1": "Macro F1"}

st.title("Results & Analysis")
run_tab, experiment_tab = st.tabs(["Last workflow run", "Performance experiments"])


def export_button(tables: dict[str, pd.DataFrame], figures: dict, name: str):
    """Tables as CSV, plots as PNG, all in one ZIP file."""
    if st.button("Prepare export (tables and plots)", key=f"prepare-{name}", icon=":material/folder_zip:"):
        buffer = io.BytesIO()
        with st.spinner("Rendering the plots ..."), zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for key, table in tables.items():
                archive.writestr(f"{key}.csv", table.to_csv(index=False))
            try:
                for key, figure in figures.items():
                    archive.writestr(f"{key}.png", figure.to_image("png", width=1000, scale=2))
            except Exception:                     # PNG needs Chrome or Edge; HTML always works
                for key, figure in figures.items():
                    archive.writestr(f"{key}.html", figure.to_html(include_plotlyjs="cdn"))
                st.warning("No Chrome found for PNG files, so the plots were saved as HTML.")
        st.download_button("Download ZIP", buffer.getvalue(), f"{name}.zip", "application/zip", type="primary")


with run_tab:
    scores, costs = ws.load_json("6_evaluation.json"), ws.load_json("5_execution.json")
    facts = ws.state["facts"]
    if not scores or not costs or "evaluate_models" not in facts["evaluation"]:
        st.info("No results yet. Start the workflow on the screen Workflow Runner & Agent Monitor.")
    else:
        if ws.state["status"]["evaluation"] != "done":
            st.warning("These results are out of date: an earlier step has run again since the evaluation.")
        algorithms = scores["algorithms"]
        best = max(ALGORITHMS, key=lambda a: algorithms[a]["macro_f1"])
        fastest = min(ALGORITHMS, key=lambda a: costs[a]["train_seconds"])
        tiles = st.columns(4)
        tiles[0].metric("Best macro F1", f"{algorithms[best]['macro_f1']:.3f}", charts.NAMES[best], delta_color="off",
                        delta_arrow="off")
        tiles[1].metric("Fastest training", f"{costs[fastest]['train_seconds']:.2f} s", charts.NAMES[fastest],
                        delta_color="off", delta_arrow="off")
        tiles[2].metric("Test records", f"{scores['test_records']:,}")
        tiles[3].metric("Always answering 'benign'", f"{scores['majority_class_accuracy']:.1%}",
                        help="Accuracy of a classifier that always predicts the largest class. Compare accuracy with it.")

        table = pd.DataFrame([{
            "Algorithm": charts.NAMES[a], **{title: algorithms[a][k] for k, title in SCORES.items()},
            "Training (s)": costs[a]["train_seconds"], "Prediction (s)": costs[a]["predict_seconds"],
            "Peak memory (MB)": costs[a]["peak_memory_mb"], "Model size (MB)": costs[a]["model_size_mb"],
            "Parameters": ", ".join(f"{k}={v}" for k, v in costs[a]["parameters"].items())} for a in ALGORITHMS])
        st.subheader("Comparison")
        st.dataframe(table, hide_index=True, width="stretch")

        f1 = {a: {c: v["f1"] for c, v in algorithms[a]["per_class"].items()} for a in ALGORITHMS}
        figures = {
            "scores": charts.algorithm_bars(algorithms, SCORES, "Scores on the test data"),
            "f1_per_class": charts.algorithm_bars(f1, {c: c for c in LABELS}, "F1 per class", y_title="F1"),
            "confusion_matrices": charts.confusion({a: algorithms[a]["confusion_matrix"] for a in ALGORITHMS}),
            "training_time": charts.bars({charts.NAMES[a]: costs[a]["train_seconds"] for a in ALGORITHMS},
                                         "Training time", " s"),
            "memory": charts.bars({charts.NAMES[a]: costs[a]["peak_memory_mb"] for a in ALGORITHMS},
                                  "Additional memory during training", " MB")}
        left, right = st.columns(2)
        left.plotly_chart(figures["scores"], width="stretch")
        right.plotly_chart(figures["f1_per_class"], width="stretch")
        st.plotly_chart(figures["confusion_matrices"], width="stretch")
        left, right = st.columns(2)
        left.plotly_chart(figures["training_time"], width="stretch")
        right.plotly_chart(figures["memory"], width="stretch")

        st.subheader("Are the differences significant?")
        mcnemar = pd.DataFrame([{
            "Pair": " vs ".join(charts.NAMES[a] for a in pair.split(" vs ")),
            "Only first correct": t["only_first_correct"], "Only second correct": t["only_second_correct"],
            "Chi-square": t["statistic"], "p-value": "< 0.0001" if t["p_value"] < 1e-4 else f"{t['p_value']:.4f}",
            "Significant": "yes" if t["significant"] else "no"} for pair, t in scores["mcnemar"].items()])
        left, right = st.columns([3, 2])
        left.markdown("**McNemar test** on the same test records")
        left.dataframe(mcnemar, hide_index=True, width="stretch")
        tables = {"comparison": table, "mcnemar": mcnemar, "f1_per_class": pd.DataFrame(f1).rename_axis("class").reset_index()}
        cv = scores.get("cross_validation")
        if cv:
            cv_table = pd.DataFrame([{"Algorithm": charts.NAMES[a], "Mean macro F1": cv[a]["mean"],
                                      "Standard deviation": cv[a]["std"]} for a in ALGORITHMS])
            right.markdown(f"**{cv['folds']}-fold cross-validation** on {cv['records']:,} training records")
            right.dataframe(cv_table, hide_index=True, width="stretch")
            tables["cross_validation"] = cv_table

        st.subheader("Output examples")
        a = st.segmented_control("Algorithm", ALGORITHMS, default=best, format_func=charts.NAMES.get) or best
        predictions_tab, inside_tab = st.tabs(["Predictions", "What the model learned"])
        with predictions_tab:
            test = ws.load("3_test.parquet", ["url", "label"])
            predicted = ws.load(f"5_pred_{a}.parquet")["predicted"]
            if len(test) == len(predicted):
                test["predicted"] = [LABELS[i] for i in predicted]
                c1, c2 = st.columns(2)
                kind = c1.selectbox("Show", ["All", "Correct", "Wrong"])
                label = c2.selectbox("True class", ["All", *LABELS])
                hit = test["label"] == test["predicted"]
                rows = test[{"All": hit | ~hit, "Correct": hit, "Wrong": ~hit}[kind]]
                rows = rows if label == "All" else rows[rows["label"] == label]
                st.dataframe(rows.sample(min(100, len(rows)), random_state=0), hide_index=True, width="stretch")
            else:
                st.info("The test data has changed. Run the algorithms again to see predictions.")
        with inside_tab:
            saved = joblib.load(ws.path(f"models/{a}.joblib"))
            model, columns = saved["model"], saved["columns"]
            if a == "naive_bayes":
                st.markdown("Mean of every feature per class, as estimated by Naive Bayes:")
                st.dataframe(pd.DataFrame(model.theta_, LABELS, columns).T.round(3), width="stretch")
            else:
                top = pd.Series(model.feature_importances_, columns).nlargest(10).round(3).to_dict()
                st.plotly_chart(charts.bars(top, "The ten most important features (impurity decrease)"), width="stretch")
                if a == "decision_tree":
                    st.markdown("First levels of the tree:")
                    st.code(export_text(model, feature_names=columns, class_names=LABELS, max_depth=2), language=None)
        st.divider()
        export_button(tables, figures, "workflow_results")

with experiment_tab:
    names = ["dataset_size", "step_times", "max_depth", "n_estimators", "outlier_removal", "scheme_features"]
    data = {n: pd.read_csv(EXPERIMENTS / f"{n}.csv") for n in names if (EXPERIMENTS / f"{n}.csv").exists()}
    if len(data) < len(names):
        st.info("Run `python experiments/run_experiments.py` first.")
    else:
        agent_file = EXPERIMENTS / "agent_times.csv"
        if agent_file.exists():
            data["agent_times"] = pd.read_csv(agent_file)
        figures = charts.experiment_figures(data)
        st.caption("Made by experiments/run_experiments.py: the same tools as the agents use, without the language model.")
        for pair in (("f1_by_size", "time_by_size"), ("memory_by_size", "step_times"), ("f1_by_depth", "f1_by_trees"),
                     ("outlier_removal", "scheme_features")):
            for column, key in zip(st.columns(2), pair):
                column.plotly_chart(figures[key], width="stretch")
        if "agent_times" in data:
            st.subheader("Time and language model calls per agent")
            keys = [k for k in figures if k.startswith("agent_times_")]
            for column, key in zip(st.columns(2), (keys[0], keys[-1])):
                column.plotly_chart(figures[key], width="stretch", key=key)
            st.dataframe(data["agent_times"], hide_index=True, width="stretch")
        with st.expander("All numbers as tables"):
            for name, frame in data.items():
                st.markdown(f"**{name}**")
                st.dataframe(frame, hide_index=True, width="stretch")
        export_button(data, figures, "experiment_results")
