
import streamlit as st
import pandas as pd
import plotly.express as px
import json
import hmac

from pathlib import Path
from openai import OpenAI

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RevenueIQ AI Business Analyst",
    page_icon="🤖",
    layout="wide"
)

st.title("RevenueIQ Copilot")

st.subheader(
    "AI Business Analyst & Decision Intelligence"
)

st.caption(
    "Portfolio demonstration | Synthetic business data"
)

# ==========================================
# 2. LOAD DATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

@st.cache_data
def load_data():

    df = pd.read_csv(
        BASE_DIR / "sales_data.csv"
    )

    df["Lead_Date"] = pd.to_datetime(
        df["Lead_Date"]
    )

    df["Month"] = (
        df["Lead_Date"]
        .dt.to_period("M")
        .astype(str)
    )

    return df

df = load_data()

# ==========================================
# 3. BUSINESS KPI CALCULATIONS
# ==========================================

leads = len(df)
sales = int(df["Converted"].sum())
contacts = int(df["Contacted"].sum())

booked = float(df["Sale_Value"].sum())

collected = float(
    df["Collected_Revenue"].sum()
)

failures = int(
    df["Payment_Failed"].sum()
)

cost = float(
    df["Acquisition_Cost"].sum()
)

metrics = {
    "Total_Leads": leads,
    "Contacted_Leads": contacts,
    "Total_Sales": sales,
    "Conversion_Rate_Pct":
        round(sales / leads * 100, 2),
    "Contact_Rate_Pct":
        round(contacts / leads * 100, 2),
    "Booked_Revenue": booked,
    "Collected_Revenue": collected,
    "Payment_Failures": failures,
    "Payment_Failure_Rate_Pct":
        round(failures / sales * 100, 2)
        if sales else None,
    "Uncollected_Revenue": booked - collected,
    "Acquisition_Spend": cost,
    "Customer_Acquisition_Cost":
        round(cost / sales, 2)
        if sales else None,
    "Revenue_Per_Lead":
        round(collected / leads, 2)
}

# ==========================================
# 4. DISPLAY EXECUTIVE KPIs
# ==========================================

a, b, c, d = st.columns(4)

a.metric("Total Leads", f"{leads:,}")

b.metric("Total Sales", f"{sales:,}")

c.metric(
    "Conversion Rate",
    f"{metrics['Conversion_Rate_Pct']:.2f}%"
)

d.metric(
    "Collected Revenue",
    f"${collected:,.0f}"
)

# ==========================================
# 5. ANALYTICS ENGINE
# ==========================================

def summarize(data, dimension):

    summary = data.groupby(dimension).agg(

        Leads=("Lead_ID", "count"),

        Contacted=("Contacted", "sum"),

        Sales=("Converted", "sum"),

        Booked_Revenue=("Sale_Value", "sum"),

        Collected_Revenue=(
            "Collected_Revenue", "sum"
        ),

        Payment_Failures=(
            "Payment_Failed", "sum"
        ),

        Acquisition_Cost=(
            "Acquisition_Cost", "sum"
        )

    ).reset_index()

    summary["Conversion_Rate_Pct"] = (
        summary["Sales"] /
        summary["Leads"] * 100
    )

    summary["Payment_Failure_Rate_Pct"] = (
        summary["Payment_Failures"] /
        summary["Sales"].replace(0, float("nan"))
        * 100
    )

    summary["Revenue_Per_Lead"] = (
        summary["Collected_Revenue"] /
        summary["Leads"]
    )

    summary["CAC"] = (
        summary["Acquisition_Cost"] /
        summary["Sales"].replace(0, float("nan"))
    )

    return summary.round(2)


channel = summarize(df, "Lead_Source")

advisor = summarize(df, "Sales_Advisor")

product = summarize(df, "Product")

monthly = summarize(df, "Month")

buyers = df[df["Converted"] == 1]

payment = buyers.groupby("Payment_Method").agg(
    Sales=("Converted", "sum"),
    Failures=("Payment_Failed", "sum"),
    Booked_Revenue=("Sale_Value", "sum"),
    Collected_Revenue=("Collected_Revenue", "sum")
).reset_index()

payment["Failure_Rate_Pct"] = (
    payment["Failures"] /
    payment["Sales"] * 100
).round(2)

payment["Uncollected_Revenue"] = (
    payment["Booked_Revenue"] -
    payment["Collected_Revenue"]
)

# ==========================================
# 6. PREPARE VERIFIED BUSINESS CONTEXT
# ==========================================

business_context = {

    "Dataset_Type": "Synthetic",

    "Currency": "CAD",

    "Date_From":
        str(df["Lead_Date"].min().date()),

    "Date_To":
        str(df["Lead_Date"].max().date()),

    "Executive_Metrics": metrics,

    "Channel_Performance":
        json.loads(channel.to_json(
            orient="records"
        )),

    "Advisor_Performance":
        json.loads(advisor.to_json(
            orient="records"
        )),

    "Product_Performance":
        json.loads(product.to_json(
            orient="records"
        )),

    "Monthly_Performance":
        json.loads(monthly.to_json(
            orient="records"
        )),

    "Payment_Performance":
        json.loads(payment.to_json(
            orient="records"
        ))
}

# ==========================================
# 7. ANALYTICS EVIDENCE
# ==========================================

st.divider()

st.header("Business Performance Evidence")

reports = {

    "Lead Source": (
        channel, "Lead_Source",
        "Conversion_Rate_Pct"
    ),

    "Monthly Revenue": (
        monthly, "Month",
        "Collected_Revenue"
    ),

    "Sales Advisor": (
        advisor, "Sales_Advisor",
        "Conversion_Rate_Pct"
    ),

    "Product": (
        product, "Product",
        "Collected_Revenue"
    ),

    "Payment Risk": (
        payment, "Payment_Method",
        "Failure_Rate_Pct"
    )
}

selected = st.selectbox(
    "Select analytical view",
    list(reports.keys())
)

report, x_axis, y_axis = reports[selected]

fig = px.bar(
    report,
    x=x_axis,
    y=y_axis,
    title=selected
)

st.plotly_chart(fig)

with st.expander("View supporting data"):

    st.dataframe(
        report,
        hide_index=True
    )

st.download_button(
    "Download Business Report",
    report.to_csv(index=False),
    "business_analysis.csv",
    "text/csv"
)

# ==========================================
# 8. SECURE OPENAI CONFIGURATION
# ==========================================

try:

    api_key = st.secrets.get(
        "OPENAI_API_KEY", ""
    )

    access_code = st.secrets.get(
        "AI_ACCESS_CODE", ""
    )

    model_name = st.secrets.get(
        "OPENAI_MODEL",
        "gpt-6.3-astra"
    )

except Exception:

    api_key = ""
    access_code = ""
    model_name = "gpt-6.3-astra"

# ==========================================
# 9. AI BUSINESS ANALYST INSTRUCTIONS
# ==========================================

SYSTEM_PROMPT = """
You are the RevenueIQ AI Business Analyst.

Act as a senior business analyst and
sales intelligence consultant.

Use only the verified business metrics
provided in the context.

Your responsibilities include:

1. Analyze business performance.
2. Identify meaningful trends.
3. Identify potential business problems.
4. Assess revenue and conversion risks.
5. Recommend actionable interventions.
6. Generate business requirements when asked.
7. Generate acceptance criteria when asked.
8. Prioritize recommendations based on evidence.

IMPORTANT RULES:

- Never fabricate statistics.
- Distinguish facts from assumptions.
- Do not confuse correlation with causation.
- State when the available data is insufficient.
- Consider sample sizes when comparing groups.
- Monthly metrics use lead acquisition dates,
  not actual transaction dates.
- Payment failures represent simulated
  uncollected revenue, not permanent losses.
- All business data is synthetic.

For analytical questions, structure responses as:

Executive Summary
Key Findings
Potential Drivers
Recommended Actions
Success Metrics
Limitations

For business requirements, provide:

Business Objective
Problem Statement
Functional Requirements
Business Rules
Acceptance Criteria
Success KPIs
Risks and Dependencies

Only answer business analysis questions relevant
to the supplied RevenueIQ data and project.
"""

# ==========================================
# 10. GENERATIVE AI FUNCTION
# ==========================================

def analyze_business(question):

    client = OpenAI(
        api_key=api_key,
        timeout=60.0,
        max_retries=1
    )

    response = client.responses.create(

        model=model_name,

        instructions=SYSTEM_PROMPT,

        input=(
            "VERIFIED BUSINESS CONTEXT:\n"
            + json.dumps(business_context)
            + "\n\nBUSINESS QUESTION:\n"
            + question
        ),

        max_output_tokens=2000,
        store=False

    )

    return response.output_text

# ==========================================
# 11. AI BUSINESS ANALYST INTERFACE
# ==========================================

st.divider()

st.header("Ask Your AI Business Analyst")

st.caption(
    "Ask questions about the synthetic business data "
    "or generate business requirements."
)

questions = [

    "Generate an executive performance summary.",

    "Which lead sources should management prioritize?",

    "Identify potential revenue risks.",

    "How can we improve sales conversion?",

    "Analyze payment failure performance.",

    "Evaluate sales advisor performance.",

    "Create business requirements for improving "
    "lead conversion.",

    "Create an action plan to improve "
    "collected revenue.",

    "Custom Question"

]

selected_question = st.selectbox(
    "Suggested business questions",
    questions
)

if selected_question == "Custom Question":

    question = st.text_area(
        "Enter your business question",
        max_chars=1500
    )

else:

    question = selected_question

# Public visitors can use the analytical reports.
# Live paid AI access requires a private code.

if api_key and access_code:

    entered_code = st.text_input(
        "Live AI access code",
        type="password"
    )

    authorized = hmac.compare_digest(
        entered_code.encode(),
        access_code.encode()
    )

else:

    authorized = False

if not authorized:

    st.info(
        "Public demonstration mode. "
        "Business performance reports are available. "
        "Live AI analysis requires authorized access."
    )

if st.button(
    "Generate AI Analysis",
    disabled=not authorized
):

    if not question.strip():

        st.warning("Enter a business question.")

    else:

        with st.spinner(
            "Analyzing business performance..."
        ):

            try:

                answer = analyze_business(question)

                if answer:

                    st.session_state["ai_answer"] = answer

                else:

                    st.warning(
                        "No text response was returned."
                    )

            except Exception:

                st.error(
                    "AI analysis could not be completed. "
                    "Check your API key, billing, "
                    "model access and API limits."
                )

# ==========================================
# 12. DISPLAY AND EXPORT AI RESPONSE
# ==========================================

if authorized and st.session_state.get("ai_answer"):

    st.divider()

    st.subheader("AI Business Analyst Response")

    st.markdown(
        st.session_state["ai_answer"]
    )

    st.download_button(

        "Download AI Business Analysis",

        st.session_state["ai_answer"],

        "ai_business_analysis.md",

        "text/markdown"

    )

st.caption(
    "RevenueIQ | Generative AI | Business Intelligence "
    "| Synthetic Data"
)
