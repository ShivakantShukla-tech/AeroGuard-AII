import hashlib
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st
from google import genai
from google.genai.errors import APIError


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "engine_model.pkl"
SENSORS_PATH = BASE_DIR / "useful_sensors.pkl"
DATASETS = ["FD001", "FD002", "FD003", "FD004"]
MODEL_NAME = "gemini-3.5-flash-lite"

index_names = ["unit_nr", "time_cycles"]
setting_names = ["setting_1", "setting_2", "setting_3"]
sensor_names = [f"s_{i}" for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(SENSORS_PATH)
    return model, features


@st.cache_data(max_entries=4)
def load_test_data(dataset_name: str) -> pd.DataFrame:
    data_path = BASE_DIR / f"test_{dataset_name}.txt"
    return pd.read_csv(
        data_path,
        sep=r"\s+",
        header=None,
        names=col_names,
    )


@st.cache_data(max_entries=8)
def parse_uploaded_flight_data(file_bytes: bytes) -> pd.DataFrame:
    text = file_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        return pd.DataFrame()

    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if not first_line:
        return pd.DataFrame()

    if "," in first_line:
        sep = ","
        tokens = [tok.strip() for tok in first_line.split(",")]
    elif "\t" in first_line:
        sep = "\t"
        tokens = [tok.strip() for tok in first_line.split("\t")]
    else:
        sep = r"\s+"
        tokens = first_line.split()

    def _is_number(value: str) -> bool:
        try:
            float(value)
            return True
        except ValueError:
            return False

    if not all(_is_number(tok) for tok in tokens):
        df = pd.read_csv(StringIO(text), sep=sep)
        df.columns = [str(col).strip() for col in df.columns]
        return df

    if len(tokens) == len(col_names):
        return pd.read_csv(StringIO(text), sep=sep, header=None, names=col_names)

    return pd.read_csv(StringIO(text), sep=sep, header=None)


@st.cache_data(max_entries=8)
def build_fleet_overview(
    _model,
    _test_df: pd.DataFrame,
    features: list[str],
    source_key: str,
) -> pd.DataFrame:
    all_last = _test_df.groupby("unit_nr").last().reset_index()
    all_last["Predicted_RUL"] = np.round(
        np.clip(_model.predict(all_last[features]).astype(float), 0, 125),
        1,
    )
    all_last["Status"] = np.where(
        all_last["Predicted_RUL"] < 25,
        "🚨 Critical (तुरंत जांच)",
        np.where(all_last["Predicted_RUL"] < 60, "⚠️ Warning", "✅ Healthy"),
    )
    return all_last[["unit_nr", "time_cycles", "Predicted_RUL", "Status"]].sort_values(
        by="Predicted_RUL"
    )


st.set_page_config(page_title="AeroGuard AI — Engine Health Analysis", layout="wide")
st.title("AeroGuard AI — Engine Health Analysis")
st.caption("Remaining useful life estimate and SHAP sensor impact analysis")

# यूज़र को डेटासेट चुनने का विकल्प दें
selected_ds = st.sidebar.selectbox(
    "फ्लाइट कंडीशन / डेटासेट चुनें:",
    DATASETS,
    key="selected_ds",
)
if selected_ds is None:
    st.error("Please select a dataset.")
    st.stop()

uploaded_file = st.sidebar.file_uploader(
    "Upload Custom Flight CSV",
    type=["csv", "txt"],
    key="custom_flight_csv",
    help="Optional: upload a custom flight sensor CSV or CMAPSS-format TXT log to analyze live data.",
)

if uploaded_file is not None:
    st.sidebar.success(f"Live upload active: {uploaded_file.name}")
    required_files = [MODEL_PATH, SENSORS_PATH]
    missing_files = [path.name for path in required_files if not path.is_file()]
    if missing_files:
        st.error("Required project files are missing: " + ", ".join(missing_files))
        st.stop()

    model, useful_sensors = load_model()
    file_bytes = uploaded_file.getvalue()
    try:
        test_df = parse_uploaded_flight_data(file_bytes).copy()
    except Exception as exc:
        st.error(f"Could not parse {uploaded_file.name}: {exc}")
        st.stop()

    if test_df.empty:
        st.error(f"No rows were found in {uploaded_file.name}.")
        st.stop()

    required_cols = ["unit_nr", "time_cycles", *useful_sensors]
    missing_cols = [str(col) for col in required_cols if col not in test_df.columns]
    if missing_cols:
        st.error(
            "Uploaded file is missing required columns: "
            + ", ".join(missing_cols)
            + ". Expected CMAPSS 26-column format or headers: unit_nr, time_cycles, and model features."
        )
        st.stop()

    for col in required_cols:
        test_df[col] = pd.to_numeric(test_df[col], errors="coerce")
    if test_df[required_cols].isna().any().any():
        st.error(f"{uploaded_file.name} contains non-numeric or missing values in required columns.")
        st.stop()

    test_df = test_df.sort_values(["unit_nr", "time_cycles"], kind="mergesort")
    source_label = uploaded_file.name
    source_key = f"upload:{hashlib.sha256(file_bytes).hexdigest()}"
else:
    test_data_path = BASE_DIR / f"test_{selected_ds}.txt"
    required_files = [MODEL_PATH, SENSORS_PATH, test_data_path]
    missing_files = [path.name for path in required_files if not path.is_file()]
    if missing_files:
        st.error("Required project files are missing: " + ", ".join(missing_files))
        st.stop()

    model, useful_sensors = load_model()
    test_df = load_test_data(selected_ds)
    source_label = selected_ds
    source_key = f"nasa:{selected_ds}"

engine_ids = sorted(int(engine_id) for engine_id in test_df["unit_nr"].dropna().unique())
if not engine_ids:
    st.error(f"No engine records were found in {source_label}.")
    st.stop()

default_engine = 34 if 34 in engine_ids else engine_ids[0]
selected_engine = st.selectbox(
    "Select engine",
    engine_ids,
    index=engine_ids.index(default_engine),
    key="selected_engine",
)
if selected_engine is None:
    st.error("Please select an engine.")
    st.stop()

engine_rows = test_df[test_df["unit_nr"] == selected_engine]
engine_data = engine_rows.iloc[[-1]][useful_sensors]
predicted_rul = float(model.predict(engine_data)[0])

shap_values = shap.TreeExplainer(model).shap_values(engine_data)[0]
shap_df = pd.DataFrame(
    {
        "Sensor": useful_sensors,
        "Impact": shap_values,
    }
).sort_values("Impact")

top_sensor = str(shap_df.iloc[0]["Sensor"])
top_impact = float(shap_df.iloc[0]["Impact"])

metric_col, engine_col, dataset_col = st.columns(3)
with metric_col:
    st.metric("Estimated remaining life", f"{predicted_rul:.1f} cycles")
with engine_col:
    st.metric("Selected engine", f"#{selected_engine}")
with dataset_col:
    st.metric("Data source" if uploaded_file is not None else "Dataset", source_label)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Top sensor impacts")
    st.dataframe(
        shap_df.head(7),
        width="stretch",
        hide_index=True,
        alt=f"Top 7 sensor impacts on estimated RUL for {source_label} engine #{selected_engine}, led by {top_sensor}",
    )
with col2:
    st.subheader("Explainable AI (XAI)")
    st.caption("Negative impacts indicate sensors reducing the RUL estimate.")
    fig_shap = px.bar(
        shap_df.head(7),
        x="Impact",
        y="Sensor",
        orientation="h",
        color="Impact",
        color_continuous_scale=["red", "yellow", "green"],
    )
    fig_shap.update_layout(
        height=350,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
    )
    st.plotly_chart(
        fig_shap,
        width="stretch",
        alt=f"SHAP impact values for top 7 sensors on {source_label} engine #{selected_engine}, with {top_sensor} at {top_impact:+.2f}",
    )

st.divider()
st.subheader(f"📋 {source_label} Fleet Overview: सभी इंजनों की एक साथ स्थिति")

fleet_overview = build_fleet_overview(model, test_df, useful_sensors, source_key)
critical_count = int((fleet_overview["Predicted_RUL"] < 25).sum())
warning_count = int(
    ((fleet_overview["Predicted_RUL"] >= 25) & (fleet_overview["Predicted_RUL"] < 60)).sum()
)

# केवल खराब और चेतावनी वाले इंजन सबसे ऊपर दिखाएं
st.dataframe(
    fleet_overview,
    width="stretch",
    hide_index=True,
    column_config={
        "Predicted_RUL": st.column_config.NumberColumn("Predicted_RUL", format="%.1f"),
    },
    alt=(
        f"{source_label} fleet overview of {len(fleet_overview)} engines sorted by "
        f"estimated RUL: {critical_count} critical and {warning_count} warning"
    ),
)

st.divider()
st.subheader("GenAI Maintenance Copilot")
st.caption("The API key is used for this session and is not written to a file.")
api_key = st.text_input("Gemini API key", type="password")

if st.button("Generate maintenance checklist"):
    if not api_key.strip():
        st.warning("Enter your Gemini API key to generate a checklist.")
    else:
        top_3_culprits = ", ".join(shap_df.head(3)["Sensor"].tolist())
        prompt = (
            f"You are a careful aircraft maintenance assistant. Engine "
            f"#{selected_engine} has an estimated RUL of {predicted_rul:.1f} "
            f"cycles. SHAP identifies these top sensor impacts: {top_3_culprits}. "
            "Give a concise 3-bullet checklist in simple Hinglish covering "
            "likely components and what certified ground staff should inspect. "
            "Do not declare the aircraft safe to fly or issue flight clearance; "
            "state that a certified maintenance professional must decide."
        )

        with st.spinner("Generating maintenance checklist..."):
            try:
                client = genai.Client(api_key=api_key.strip())
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt,
                )
                text_parts = []
                for candidate in response.candidates or []:
                    content = candidate.content
                    if content is not None:
                        text_parts.extend(
                            part.text
                            for part in content.parts or []
                            if part.text
                        )

                answer = "\n".join(text_parts)
                if answer:
                    st.info(answer)
                else:
                    st.warning("Gemini returned no text response.")
            except APIError as exc:
                st.error(f"Gemini API error: {exc}")
