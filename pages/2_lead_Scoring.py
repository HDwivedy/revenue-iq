
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import json

from pathlib import Path

st.set_page_config(
    page_title="AI Lead Scoring",
    page_icon="🎯",
    layout="wide"
)

st.title("AI Predictive Lead Scoring")

st.caption(
    "RevenueIQ | Machine Learning | Synthetic Data"
)

# ==================================
# LOAD MODEL AND DATA
# ==================================

BASE_DIR = Path(__file__).resolve().parents[1]

@st.cache_data
def load_results():

    scores = pd.read_csv(
        BASE_DIR / "scored_leads.csv"
    )

    comparison = pd.read_csv(
        BASE_DIR / "model_comparison.csv"
    )

    with open(
        BASE_DIR / "models" / "model_metrics.json"
    ) as file:

        metrics = json.load(file)

    return scores, comparison, metrics

@st.cache_resource
def load_model():

    return joblib.load(
        BASE_DIR / "models" /
        "lead_scoring_model.pkl"
    )

df, comparison, metrics = load_results()

model = load_model()

# ==================================
# EXECUTIVE MODEL KPIs
# ==================================

st.header("Machine Learning Performance")

a, b, c, d = st.columns(4)

a.metric(
    "Selected Model",
    metrics["Best_Model"]
)

b.metric(
    "ROC-AUC",
    f'{metrics["ROC_AUC"]:.3f}'
)

c.metric(
    "Top 20% Lift",
    f'{metrics["Top_20_Lift"]:.2f}x'
)

d.metric(
    "Sales Capture",
    f'{metrics["Top_20_Sales_Capture"]:.1%}'
)

a, b, c = st.columns(3)

a.metric(
    "Baseline Conversion",
    f'{metrics["Baseline_Conversion_Rate"]:.2%}'
)

b.metric(
    "Priority Conversion",
    f'{metrics["Top_20_Conversion_Rate"]:.2%}'
)

c.metric(
    "Average Precision",
    f'{metrics["Average_Precision"]:.3f}'
)

# ==================================
# MODEL COMPARISON
# ==================================

st.header("Model Comparison")

st.dataframe(
    comparison.round(4),
    hide_index=True
)

# ==================================
# LEAD PRIORITY ANALYSIS
# ==================================

st.header("Lead Priority Distribution")

summary = df.groupby("Lead_Priority").agg(
    Leads=("Lead_ID", "count"),
    Sales=("Converted", "sum"),
    Average_Score=("Lead_Score", "mean")
).reset_index()

summary["Actual_Conversion"] = (
    summary["Sales"] / summary["Leads"] * 100
)

left, right = st.columns(2)

with left:

    fig = px.pie(
        summary,
        names="Lead_Priority",
        values="Leads",
        title="Lead Priority Distribution",
        hole=0.45
    )

    st.plotly_chart(fig)

with right:

    fig = px.bar(
        summary,
        x="Lead_Priority",
        y="Actual_Conversion",
        color="Lead_Priority",
        title="Actual Conversion by Priority"
    )

    st.plotly_chart(fig)

# ==================================
# HISTORICAL SCORED LEADS
# ==================================

st.header("Ranked Lead Portfolio")

priority = st.multiselect(

    "Select Priority",

    ["High", "Medium", "Low"],

    default=["High", "Medium", "Low"]
)

filtered = df[
    df["Lead_Priority"].isin(priority)
]

columns = [
    "Lead_ID",
    "Lead_Source",
    "Sales_Advisor",
    "Lead_Score",
    "Lead_Priority"
]

st.dataframe(
    filtered[columns],
    hide_index=True
)

st.download_button(
    "Download Scored Leads",
    filtered[columns].to_csv(index=False),
    "priority_leads.csv",
    "text/csv"
)

# ==================================
# LIVE LEAD SCORING SIMULATOR
# ==================================

st.divider()

st.header("Predict Conversion for a New Lead")

with st.form("lead_prediction"):

    a, b = st.columns(2)

    with a:

        source = st.selectbox(
            "Lead Source",
            sorted(df["Lead_Source"].unique())
        )

        campaign = st.selectbox(
            "Campaign",
            sorted(df["Campaign"].unique())
        )

        advisor = st.selectbox(
            "Sales Advisor",
            sorted(df["Sales_Advisor"].unique())
        )

        product = st.selectbox(
            "Product",
            sorted(df["Product"].unique())
        )

    with b:

        speed = st.number_input(
            "Speed to Lead (Minutes)",
            min_value=1,
            max_value=240,
            value=10
        )

        attempts = st.number_input(
            "Contact Attempts",
            min_value=1,
            max_value=10,
            value=2
        )

        contacted = st.selectbox(
            "Customer Contacted",
            ["Yes", "No"]
        )

    submitted = st.form_submit_button(
        "Predict Conversion Probability"
    )

if submitted:

    new_lead = pd.DataFrame([{

        "Lead_Source": source,

        "Campaign": campaign,

        "Sales_Advisor": advisor,

        "Product": product,

        "Speed_to_Lead_Minutes": speed,

        "Contact_Attempts": attempts,

        "Contacted": 1 if contacted == "Yes" else 0

    }])

    probability = float(
        model.predict_proba(new_lead)[0, 1]
    )

    if probability >= metrics[
        "High_Priority_Threshold"
    ]:

        priority_result = "High"

    elif probability >= metrics[
        "Medium_Priority_Threshold"
    ]:

        priority_result = "Medium"

    else:

        priority_result = "Low"

    a, b = st.columns(2)

    a.metric(
        "Conversion Probability",
        f"{probability:.2%}"
    )

    b.metric(
        "Lead Priority",
        priority_result
    )

    st.progress(probability)

    st.caption(
        "Prediction from a model trained on "
        "synthetic historical sales data."
    )
