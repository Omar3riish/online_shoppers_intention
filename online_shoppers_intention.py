from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from model_utils import build_preprocessing_pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "online_shoppers_intention.csv"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "purchase_intent_pipeline.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"

st.set_page_config(
    page_title="E-Commerce Purchase Intent",
    page_icon="🛍️",
    layout="wide",
)

st.title("E-Commerce Purchase Intent")
st.caption(
    "Session-level purchase-intent scoring using the UCI Online Shoppers "
    "Purchasing Intention dataset. This is a portfolio prototype, not a live "
    "clickstream or production recommendation system."
)

MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPES = ["Returning_Visitor", "New_Visitor", "Other"]


@st.cache_resource
def load_model():
    """Load the notebook artifact, or train a clearly labelled demo model."""
    if MODEL_PATH.exists():
        pipeline = joblib.load(MODEL_PATH)
        metadata = {}
        if METADATA_PATH.exists():
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        return pipeline, float(metadata.get("optimal_f1_threshold", 0.5)), "notebook artifact", None

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "The model artifact and source CSV are missing. Add the dataset "
            "to the repository or run the notebook to generate artifacts."
        )

    data = pd.read_csv(DATA_PATH).drop_duplicates().copy()
    X = data.drop(columns=["Revenue"])
    y = data["Revenue"].astype(int)

    pipeline = Pipeline([
        ("prep", build_preprocessing_pipeline(include_page_values=True)),
        ("clf", HistGradientBoostingClassifier(
            min_samples_leaf=60,
            max_leaf_nodes=23,
            max_iter=150,
            learning_rate=0.02,
            l2_regularization=1.0,
            random_state=42,
        )),
    ])
    pipeline.fit(X, y)
    return pipeline, 0.5, "app demo model (trained on the bundled dataset)", (
        "The saved notebook artifact was not found. The app trained a demo model "
        "on the bundled dataset; its displayed probability is illustrative and "
        "the notebook's held-out test metrics do not describe this fitted model."
    )


try:
    model, threshold, model_source, model_notice = load_model()
except Exception as exc:
    st.error(f"Model could not be loaded: {exc}")
    st.stop()

st.caption(f"Model source: {model_source}")
if model_notice:
    st.warning(model_notice)

with st.sidebar:
    st.header("Session inputs")
    st.caption("Enter a completed or in-progress session summary.")
    admin_pages = st.number_input("Administrative pages", 0, 50, 2)
    admin_duration = st.number_input("Administrative duration (seconds)", 0.0, 5000.0, 45.0)
    info_pages = st.number_input("Informational pages", 0, 50, 0)
    info_duration = st.number_input("Informational duration (seconds)", 0.0, 5000.0, 0.0)
    product_pages = st.number_input("Product-related pages", 0, 500, 15)
    product_duration = st.number_input("Product-related duration (seconds)", 0.0, 20000.0, 450.0)
    bounce_rate = st.slider("Bounce rate", 0.0, 1.0, 0.02, 0.005)
    exit_rate = st.slider("Exit rate", 0.0, 1.0, 0.03, 0.005)
    page_values = st.number_input("Page values", 0.0, 10000.0, 0.0)
    special_day = st.slider("Special-day proximity", 0.0, 1.0, 0.0, 0.1)
    month = st.selectbox("Month", MONTHS, index=8)
    visitor_type = st.selectbox("Visitor type", VISITOR_TYPES)
    weekend = st.checkbox("Weekend session")
    operating_system = st.selectbox("Operating system code", list(range(1, 9)), index=1)
    browser = st.selectbox("Browser code", list(range(1, 14)), index=1)
    region = st.selectbox("Region code", list(range(1, 10)))
    traffic_type = st.selectbox("Traffic type code", list(range(1, 21)), index=1)

session = pd.DataFrame([{
    "Administrative": admin_pages,
    "Administrative_Duration": admin_duration,
    "Informational": info_pages,
    "Informational_Duration": info_duration,
    "ProductRelated": product_pages,
    "ProductRelated_Duration": product_duration,
    "BounceRates": bounce_rate,
    "ExitRates": exit_rate,
    "PageValues": page_values,
    "SpecialDay": special_day,
    "Month": month,
    "OperatingSystems": operating_system,
    "Browser": browser,
    "Region": region,
    "TrafficType": traffic_type,
    "VisitorType": visitor_type,
    "Weekend": weekend,
}])

probability = float(model.predict_proba(session)[0, 1])
prediction = probability >= threshold

left, right = st.columns([1, 1])
with left:
    st.subheader("Session summary")
    st.dataframe(session.T.rename(columns={0: "Input"}), use_container_width=True)
with right:
    st.subheader("Purchase probability")
    st.metric("Estimated probability", f"{probability:.1%}")
    st.progress(probability)
    st.caption(f"Decision threshold: {threshold:.3f}")
    if prediction:
        st.success("The model classifies this session as likely to purchase.")
    else:
        st.info("The model classifies this session as unlikely to purchase.")

st.divider()
st.subheader("How to interpret this result")
st.write(
    "This score estimates the probability that a session resembles purchasing "
    "sessions in the historical UCI dataset. It does not prove that a visitor "
    "will buy, identify the causal effect of a discount, or establish that an "
    "intervention will increase profit. Test any business action with a properly "
    "designed experiment."
)
