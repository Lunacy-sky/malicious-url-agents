"""Screen 1 - Dataset Manager: statistics, distributions and exploration of the data."""
# [PDF 2.7 Ekran 1] "Display dataset statistics: number of records, summary of features or items, and their
#   distributions. Allow basic filtering and exploration of data samples."
#   "Raw dataset" sekmesi       : kayıt sayısı, sınıf dağılımı, http önekinin sınıflara göre oranı (data leakage
#                                 kanıtı), URL uzunluğu dağılımı + filtreleme (sınıf, metin, uzunluk) ve örnekler
#   "Extracted features" sekmesi: Ajan 3'ün çıktısı (3_train.parquet): özellik dağılımları ve özet istatistik
# [TR] Burada LLM kullanılmaz; ekran dosyaları doğrudan okur.
import pandas as pd
import streamlit as st

from gui.shared import get_session
from urlagents import charts
from urlagents.config import LABELS, ROOT
from urlagents.steps.features import feature_columns

session = get_session()
raw_file = session.cfg["data"]["raw_file"]


@st.cache_data(show_spinner="Reading the dataset ...")
def load_raw(path: str, modified: float) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, encoding_errors="replace").rename(columns={"type": "label"})
    df["length"] = df["url"].str.len()
    df["has_http"] = df["url"].str.contains(r"^https?://", case=False, regex=True)
    return df


@st.cache_data
def load_table(path: str, modified: float) -> pd.DataFrame:
    return pd.read_parquet(path)


st.title("Dataset Manager")
raw_path = ROOT / raw_file
if not raw_path.exists():
    st.error(f"{raw_file} is missing. Download the dataset as described in README.md.")
    st.stop()
df = load_raw(str(raw_path), raw_path.stat().st_mtime)

raw_tab, prepared_tab = st.tabs(["Raw dataset", "Extracted features"])

with raw_tab:
    tiles = st.columns(5)
    tiles[0].metric("Records", f"{len(df):,}")
    tiles[1].metric("Classes", df["label"].nunique())
    tiles[2].metric("Repeated URLs", f"{df['url'].duplicated().sum():,}")
    tiles[3].metric("Missing values", f"{int(df[['url', 'label']].isna().sum().sum()):,}")
    tiles[4].metric("Median URL length", f"{df['length'].median():.0f}")

    left, right = st.columns(2)
    left.plotly_chart(charts.bars(df["label"].value_counts().to_dict(), "Records per class"), width="stretch")
    share = (100 * df.groupby("label")["has_http"].mean()).round(1).to_dict()
    right.plotly_chart(charts.bars(share, "URLs that start with http:// or https://, per class", "%"), width="stretch")
    right.caption("The prefix depends on how the file was collected, not on the pages. "
                  "The Data Transformation agent removes it, so that the models cannot use it as a shortcut.")
    st.plotly_chart(charts.histogram_per_class(df, "length", "URL length in characters (up to the 99th percentile)"),
                    width="stretch")

    st.subheader("Explore the records")
    c1, c2, c3 = st.columns([2, 2, 2])
    classes = c1.multiselect("Class", LABELS, default=LABELS)
    text = c2.text_input("URL contains", placeholder="e.g. login")
    low, high = c3.slider("URL length", 0, 500, (0, 500), help="500 includes all longer URLs")
    hit = df[df["label"].isin(classes) & (df["length"] >= low) & ((df["length"] <= high) | (high == 500))]
    if text:
        hit = hit[hit["url"].str.contains(text, case=False, regex=False)]
    st.write(f"**{len(hit):,}** records match. Random sample of up to 200:")
    # Plain text on purpose: many of these addresses are dangerous, nobody should click them.
    st.dataframe(hit.sample(min(200, len(hit)), random_state=0)[["url", "label", "length"]], width="stretch",
                 hide_index=True, column_config={"url": st.column_config.TextColumn("url", width="large")})

with prepared_tab:
    path = session.ws.path("3_train.parquet")
    if not path.exists():
        st.info("The features appear here after the Feature Extraction agent has run.")
    else:
        train = load_table(str(path), path.stat().st_mtime)
        columns = feature_columns(train)
        tiles = st.columns(3)
        tiles[0].metric("Training records", f"{len(train):,}")
        tiles[1].metric("Features", len(columns))
        tiles[2].metric("Type", "numeric")
        feature = st.selectbox("Feature", columns, index=columns.index("entropy") if "entropy" in columns else 0)
        st.plotly_chart(charts.histogram_per_class(train, feature, f"{feature} per class (up to the 99th percentile)"),
                        width="stretch")
        st.subheader("Summary of all features")
        st.dataframe(train[columns].describe().T.round(3), width="stretch")
        st.subheader("Sample")
        st.dataframe(train.sample(min(100, len(train)), random_state=0), width="stretch", hide_index=True)
