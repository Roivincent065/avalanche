# import packages
import logging
from typing import Optional

import streamlit as st
import pandas as pd
import re
import os
import plotly.express as px


# Helper function to get dataset path
def get_dataset_path():
    # Get the current script directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Construct the path to the CSV file
    csv_path = os.path.join(current_dir, "data", "customer_reviews.csv")
    return csv_path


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

    # Basic validation
    required_columns = {"SUMMARY", "PRODUCT", "SENTIMENT_SCORE"}
    if not required_columns.issubset(set(df.columns)):
        logging.error("Dataset missing required columns: %s", required_columns - set(df.columns))
        return None

    return df


# Helper function to clean text
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', '', text)
    return text


st.set_page_config(page_title="GenAI Reviews Explorer", layout="wide")
st.title("Hello, GenAI!")
st.write("This is your GenAI-powered data processing app.")

# configure logging to Streamlit logger
logging.basicConfig(level=logging.INFO)


# Layout two buttons side by side
col1, col2 = st.columns(2)

with col1:
    if st.button("📥 Ingest Dataset"):
        csv_path = get_dataset_path()
        df = load_dataset(csv_path)
        if df is None:
            st.error("Failed to load dataset — check logs and CSV format.")
        else:
            # cache the dataframe in session state
            st.session_state["df"] = df
            st.success("Dataset loaded successfully!")

with col2:
    if st.button("🧹 Parse Reviews"):
        if "df" in st.session_state:
            if "CLEANED_SUMMARY" not in st.session_state["df"].columns:
                st.session_state["df"]["CLEANED_SUMMARY"] = st.session_state["df"]["SUMMARY"].apply(clean_text)
                st.success("Reviews parsed and cleaned!")
            else:
                st.info("Reviews already parsed. Re-run ingestion to refresh.")
        else:
            st.warning("Please ingest the dataset first.")

# Display the dataset if it exists
if "df" in st.session_state:
    # Product filter dropdown
    st.subheader("🔍 Filter by Product")
    product = st.selectbox("Choose a product", ["All Products"] + list(st.session_state["df"]["PRODUCT"].unique()))
    

    if product != "All Products":
        filtered_df = st.session_state["df"][st.session_state["df"]["PRODUCT"] == product]
    else:
        filtered_df = st.session_state["df"]
    review_col, chart_col = st.columns([1.5, 1.0])

    with review_col:
        with st.container():
            st.subheader(f"📁 Reviews for {product}")
            st.dataframe(filtered_df, width="stretch", height=360)

    with chart_col:
        with st.container():
            st.subheader(f"Sentiment Score Distribution for {product}")
            # Create Plotly histogram
            fig = px.histogram(
                filtered_df,
                x="SENTIMENT_SCORE",
                nbins=10,
                title="Distribution of Sentiment Scores",
                labels={"SENTIMENT_SCORE": "Sentiment Score", "count": "Frequency"}
            )
            fig.update_layout(
                xaxis_title="Sentiment Score",
                yaxis_title="Frequency",
                showlegend=False,
                margin=dict(l=10, r=10, t=30, b=10),
                height=360,
            )
            st.plotly_chart(fig, width="stretch")
