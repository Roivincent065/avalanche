import logging
import os
import re
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st


# Helper function to get dataset path
def get_dataset_path():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(current_dir, "data", "customer_reviews.csv")


def load_dataset(path: str) -> Optional[pd.DataFrame]:
    """Load CSV dataset with basic validation and caching."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        logging.exception("Dataset not found at %s", path)
        return None
    except pd.errors.EmptyDataError:
        logging.exception("CSV file is empty: %s", path)
        return None
    except Exception:
        logging.exception("Unexpected error loading dataset: %s", path)
        return None

    required_columns = {"SUMMARY", "PRODUCT", "SENTIMENT_SCORE"}
    if not required_columns.issubset(set(df.columns)):
        logging.error(
            "Dataset missing required columns: %s",
            required_columns - set(df.columns),
        )
        return None

    return df


# Helper function to clean text
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    return re.sub(r"[^\w\s]", "", text)


# Streamlit Page Config
st.set_page_config(
    page_title="Reviews Explorer", page_icon="⚡", layout="wide"
)

# Modern Minimalist CSS with explicit fix for header overlap and dark theme conflicts
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        
        /* Make native Streamlit top bar transparent and clear top text */
        header[data-testid="stHeader"] {
            background-color: transparent !important;
        }
        
        .block-container {
            padding-top: 4.5rem !important;
            padding-bottom: 2rem;
            max-width: 1320px;
        }

        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }

        /* Typography */
        .eyebrow {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        
        h1 {
            color: #0F172A !important;
            font-size: 1.875rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.025em !important;
            margin-bottom: 0.5rem !important;
        }
        
        .subtitle {
            color: #475569;
            font-size: 0.95rem;
            margin-bottom: 1.75rem;
            max-width: 650px;
        }

        /* Fix high-contrast visibility for form labels and dropdown inputs */
        label[data-testid="stWidgetLabel"] {
            color: #0F172A !important;
            font-weight: 500 !important;
        }

        div[data-baseweb="select"] * {
            color: #0F172A !important;
            background-color: #FFFFFF !important;
        }

        .stSelectbox > div > div {
            border-radius: 8px;
            border: 1px solid #CBD5E1 !important;
            background-color: #FFFFFF !important;
        }

        /* Buttons */
        .stButton > button {
            background-color: #0F172A;
            color: #FFFFFF;
            border: 1px solid #0F172A;
            border-radius: 8px;
            padding: 0.45rem 0.9rem;
            font-weight: 500;
            font-size: 0.875rem;
            transition: all 0.15s ease-in-out;
            width: 100%;
        }
        
        .stButton > button:hover {
            background-color: #1E293B;
            border-color: #1E293B;
            color: #FFFFFF;
        }

        /* Metric Box Enhancements */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        
        [data-testid="stMetricLabel"] {
            font-size: 0.8rem !important;
            color: #64748B !important;
            font-weight: 500 !important;
        }

        [data-testid="stMetricValue"] {
            font-size: 1.5rem !important;
            font-weight: 600 !important;
            color: #0F172A !important;
        }

        /* Modern Dataframe */
        div[data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            overflow: hidden;
            background-color: #FFFFFF;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

logging.basicConfig(level=logging.INFO)

# Header Section
st.markdown('<div class="eyebrow">Intelligence Dashboard</div>', unsafe_allow_html=True)
st.markdown("<h1>GenAI Reviews Explorer</h1>", unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Monitor sentiment metrics, inspect product feedback, and extract actionable customer insights.</div>',
    unsafe_allow_html=True,
)

# Sidebar Control Center
with st.sidebar:
    st.markdown("### Data Management")
    st.caption("Load and parse customer feedback dataset.")

    if st.button("📥 Ingest Dataset"):
        csv_path = get_dataset_path()
        df = load_dataset(csv_path)
        if df is None:
            st.error("Failed to load dataset.")
        else:
            st.session_state["df"] = df
            st.success("Dataset loaded!")

    if st.button("🧹 Parse Reviews"):
        if "df" in st.session_state:
            if "CLEANED_SUMMARY" not in st.session_state["df"].columns:
                st.session_state["df"]["CLEANED_SUMMARY"] = st.session_state["df"]["SUMMARY"].apply(clean_text)
                st.success("Reviews parsed successfully!")
            else:
                st.info("Reviews already parsed.")
        else:
            st.warning("Ingest the dataset first.")

# Main Dashboard View
if "df" in st.session_state:
    df_raw = st.session_state["df"]

    # Filter Controls
    products = ["All Products"] + list(df_raw["PRODUCT"].unique())
    selected_product = st.selectbox("Filter by Product", products)

    filtered_df = df_raw if selected_product == "All Products" else df_raw[df_raw["PRODUCT"] == selected_product]

    # Quick Metrics Overview
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Reviews", f"{len(filtered_df):,}")
    m2.metric("Avg Sentiment Score", f"{filtered_df['SENTIMENT_SCORE'].mean():.2f}")
    m3.metric("Data Status", "Parsed" if "CLEANED_SUMMARY" in filtered_df.columns else "Raw")

    st.markdown("---")

    # Content Columns
    review_col, chart_col = st.columns([1.3, 1.0], gap="large")

    with review_col:
        st.markdown(f"**Customer Reviews** — *{selected_product}*")
        st.dataframe(filtered_df, use_container_width=True, height=380)

    with chart_col:
        st.markdown("**Sentiment Distribution**")

        fig = px.histogram(
            filtered_df,
            x="SENTIMENT_SCORE",
            nbins=12,
            labels={"SENTIMENT_SCORE": "Sentiment Score", "count": "Frequency"},
        )

        fig.update_traces(
            marker_color="#2563EB",
            marker_line_width=0,
            opacity=0.85,
            hovertemplate="Score: %{x}<br>Count: %{y}<extra></extra>",
        )

        fig.update_layout(
            font_family="Inter, sans-serif",
            font_color="#475569",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=10),
            height=380,
            xaxis=dict(
                showgrid=False,
                linecolor="#E2E8F0",
                tickfont=dict(size=11),
                title_font=dict(size=12, color="#64748B"),
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor="#F1F5F9",
                linecolor="#E2E8F0",
                tickfont=dict(size=11),
                title_font=dict(size=12, color="#64748B"),
            ),
            bargap=0.1,
        )

        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("👈 Open the sidebar and click **Ingest Dataset** to load data.")