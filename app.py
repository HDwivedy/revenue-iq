
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RevenueIQ",
    page_icon="📊",
    layout="wide"
)

st.title("📊 RevenueIQ")
st.subheader("Executive Sales & Revenue Intelligence")
st.caption("Portfolio demonstration | Synthetic data")

# ==========================================
# 2. LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    path = Path(__file__).parent / "sales_data.csv"
    df = pd.read_csv(path)
    df["Lead_Date"] = pd.to_datetime(df["Lead_Date"])
    return df

df = load_data()

# ==========================================
# 3. SIDEBAR FILTERS
# ==========================================

st.sidebar.header("Dashboard Filters")

date_range = st.sidebar.date_input(
    "Date Range",
    value=(
        df["Lead_Date"].min().date(),
        df["Lead_Date"].max().date()
    )
)

if len(date_range) != 2:
    st.info("Select a start and end date.")
    st.stop()

sources = st.sidebar.multiselect(
    "Lead Source",
    options=sorted(df["Lead_Source"].unique()),
    default=sorted(df["Lead_Source"].unique())
)

products = st.sidebar.multiselect(
    "Product",
    options=sorted(df["Product"].unique()),
    default=sorted(df["Product"].unique())
)

advisors = st.sidebar.multiselect(
    "Sales Advisor",
    options=sorted(df["Sales_Advisor"].unique()),
    default=sorted(df["Sales_Advisor"].unique())
)

filtered = df[
    (df["Lead_Date"].dt.date >= date_range[0]) &
    (df["Lead_Date"].dt.date <= date_range[1]) &
    (df["Lead_Source"].isin(sources)) &
    (df["Product"].isin(products)) &
    (df["Sales_Advisor"].isin(advisors))
].copy()

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# ==========================================
# 4. EXECUTIVE KPIs
# ==========================================

leads = len(filtered)
contacts = filtered["Contacted"].sum()
sales = filtered["Converted"].sum()
booked = filtered["Sale_Value"].sum()
collected = filtered["Collected_Revenue"].sum()
failures = filtered["Payment_Failed"].sum()
cost = filtered["Acquisition_Cost"].sum()

conversion = sales / leads
contact_rate = contacts / leads
failure_rate = failures / sales if sales else 0
collection_rate = collected / booked if booked else 0
cac = cost / sales if sales else 0
revenue_per_lead = collected / leads

st.header("Executive Performance Summary")

a, b, c, d = st.columns(4)

a.metric("Total Leads", f"{leads:,}")
b.metric("Total Sales", f"{sales:,}")
c.metric("Conversion Rate", f"{conversion:.2%}")
d.metric("Contact Rate", f"{contact_rate:.2%}")

a, b, c, d = st.columns(4)

a.metric("Booked Revenue", f"${booked:,.0f}")
b.metric("Collected Revenue", f"${collected:,.0f}")
c.metric("Payment Failure Rate",
         f"{failure_rate:.2%}" if sales else "N/A")
d.metric("Collection Rate",
         f"{collection_rate:.2%}" if booked else "N/A")

a, b, c, d = st.columns(4)

a.metric("Acquisition Spend", f"${cost:,.0f}")
b.metric("Customer Acquisition Cost",
         f"${cac:,.2f}" if sales else "N/A")
c.metric("Revenue per Lead", f"${revenue_per_lead:,.2f}")
d.metric("Net Contribution Proxy",
         f"${collected-cost:,.0f}")

st.divider()

# ==========================================
# 5. DASHBOARD TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Revenue Trends",
    "Channel Performance",
    "Sales Funnel",
    "Advisor Performance",
    "Payment Risk"
])

# ==========================================
# 6. REVENUE TRENDS
# ==========================================

with tab1:

    filtered["Month"] = (
        filtered["Lead_Date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    monthly = filtered.groupby("Month").agg(
        Leads=("Lead_ID", "count"),
        Sales=("Converted", "sum"),
        Booked_Revenue=("Sale_Value", "sum"),
        Collected_Revenue=("Collected_Revenue", "sum")
    ).reset_index()

    monthly["Conversion_Rate"] = (
        monthly["Sales"] / monthly["Leads"] * 100
    )

    fig = px.line(
        monthly,
        x="Month",
        y=["Booked_Revenue", "Collected_Revenue"],
        markers=True,
        title="Monthly Revenue by Lead Acquisition Month"
    )

    fig.update_layout(yaxis_title="Revenue (CAD)")
    st.plotly_chart(fig)

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            monthly,
            x="Month",
            y="Sales",
            title="Monthly Sales"
        )
        st.plotly_chart(fig)

    with right:
        fig = px.line(
            monthly,
            x="Month",
            y="Conversion_Rate",
            markers=True,
            title="Monthly Conversion Rate"
        )
        fig.update_layout(yaxis_title="Conversion (%)")
        st.plotly_chart(fig)

# ==========================================
# 7. LEAD SOURCE PERFORMANCE
# ==========================================

channel = filtered.groupby("Lead_Source").agg(
    Leads=("Lead_ID", "count"),
    Sales=("Converted", "sum"),
    Revenue=("Collected_Revenue", "sum"),
    Cost=("Acquisition_Cost", "sum"),
    Failures=("Payment_Failed", "sum")
).reset_index()

channel["Conversion_Rate"] = (
    channel["Sales"] / channel["Leads"] * 100
)

channel["Revenue_Per_Lead"] = (
    channel["Revenue"] / channel["Leads"]
)

channel["CAC"] = (
    channel["Cost"] /
    channel["Sales"].replace(0, np.nan)
)

channel["Payment_Failure_Rate"] = (
    channel["Failures"] /
    channel["Sales"].replace(0, np.nan) * 100
)

with tab2:

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            channel,
            x="Lead_Source",
            y="Conversion_Rate",
            color="Lead_Source",
            title="Conversion Rate by Lead Source"
        )
        st.plotly_chart(fig)

    with right:
        fig = px.bar(
            channel,
            x="Lead_Source",
            y="Revenue_Per_Lead",
            color="Lead_Source",
            title="Collected Revenue per Lead"
        )
        st.plotly_chart(fig)

    fig = px.scatter(
        channel,
        x="CAC",
        y="Conversion_Rate",
        size="Leads",
        color="Lead_Source",
        title="Acquisition Cost vs Conversion"
    )

    st.plotly_chart(fig)

    st.dataframe(
        channel.round(2),
        hide_index=True
    )

# ==========================================
# 8. SALES FUNNEL
# ==========================================

with tab3:

    funnel = pd.DataFrame({
        "Stage": [
            "Total Leads",
            "Contacted",
            "Converted",
            "Successful Payments"
        ],
        "Volume": [
            leads,
            contacts,
            sales,
            sales - failures
        ]
    })

    fig = px.funnel(
        funnel,
        x="Volume",
        y="Stage",
        title="End-to-End Sales Funnel"
    )

    st.plotly_chart(fig)

    st.metric(
        "Contact-to-Sale Rate",
        f"{sales / contacts:.2%}" if contacts else "N/A"
    )

# ==========================================
# 9. ADVISOR PERFORMANCE
# ==========================================

with tab4:

    advisor = filtered.groupby("Sales_Advisor").agg(
        Leads=("Lead_ID", "count"),
        Sales=("Converted", "sum"),
        Revenue=("Collected_Revenue", "sum")
    ).reset_index()

    advisor["Conversion_Rate"] = (
        advisor["Sales"] / advisor["Leads"] * 100
    )

    advisor = advisor.sort_values(
        "Revenue", ascending=False
    )

    fig = px.bar(
        advisor,
        x="Sales_Advisor",
        y="Revenue",
        color="Conversion_Rate",
        title="Advisor Revenue Performance"
    )

    st.plotly_chart(fig)

    st.dataframe(
        advisor.round(2),
        hide_index=True
    )

# ==========================================
# 10. PAYMENT RISK
# ==========================================

with tab5:

    buyers = filtered[filtered["Converted"] == 1]

    if buyers.empty:
        st.info("No converted sales to analyze.")

    else:
        payment = buyers.groupby("Payment_Method").agg(
            Sales=("Converted", "sum"),
            Failures=("Payment_Failed", "sum"),
            Booked=("Sale_Value", "sum"),
            Collected=("Collected_Revenue", "sum")
        ).reset_index()

        payment["Failure_Rate"] = (
            payment["Failures"] / payment["Sales"] * 100
        )

        payment["Lost_Revenue"] = (
            payment["Booked"] - payment["Collected"]
        )

        left, right = st.columns(2)

        with left:
            fig = px.bar(
                payment,
                x="Payment_Method",
                y="Failure_Rate",
                color="Payment_Method",
                title="Failure Rate by Payment Method"
            )
            st.plotly_chart(fig)

        with right:
            fig = px.bar(
                payment,
                x="Payment_Method",
                y="Lost_Revenue",
                color="Payment_Method",
                title="Uncollected Revenue by Payment Method"
            )
            st.plotly_chart(fig)

        st.dataframe(
            payment.round(2),
            hide_index=True
        )

# ==========================================
# 11. AUTOMATED BUSINESS INSIGHTS
# ==========================================

st.divider()
st.header("Automated Executive Insights")

if sales > 0:

    best = channel.loc[
        channel["Conversion_Rate"].idxmax()
    ]

    worst = channel.loc[
        channel["Conversion_Rate"].idxmin()
    ]

    st.success(
        f"Highest conversion: {best['Lead_Source']} "
        f"at {best['Conversion_Rate']:.2f}%."
    )

    st.warning(
        f"Lowest conversion: {worst['Lead_Source']} "
        f"at {worst['Conversion_Rate']:.2f}%."
    )

    st.info(
        f"${booked-collected:,.0f} remains uncollected "
        f"due to simulated payment failures."
    )

    st.caption(
        "Insights are rule-based observations. "
        "Review sample sizes, acquisition costs and "
        "customer mix before making business decisions."
    )

else:
    st.info("No sales in the selected period.")

# ==========================================
# 12. DOWNLOAD REPORT
# ==========================================

st.download_button(
    label="Download Channel Performance Report",
    data=channel.to_csv(index=False),
    file_name="channel_performance.csv",
    mime="text/csv"
)

st.caption(
    "RevenueIQ | AI & Analytics Portfolio Project | "
    "Synthetic Data"
)
