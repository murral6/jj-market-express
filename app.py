# Import libraries
import streamlit as st
import duckdb
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from datetime import datetime, date, time, timedelta

# Configure the Streamlit page
st.set_page_config(
    page_title="J&J Market Express",
    page_icon="🛒",
    layout="wide"
)

# Display the application title
st.title("J&J Market Express")
st.write("Check store activity and estimated order wait times before placing your order.")


# Define file paths
from pathlib import Path

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "jj_market_express.duckdb"
MODEL_PATH = BASE_DIR / "pickup_time_model.pkl"


# Load the database and model
@st.cache_resource
def load_resources():
    # Connect to the DuckDB database
    con = duckdb.connect(str(DB_PATH), read_only=True)

    # Load the trained Random Forest model
    model = joblib.load(MODEL_PATH)

    return con, model


con, pickup_model = load_resources()


# Retrieve available stores from the database
stores = con.execute("""
    SELECT store_id, store_name
    FROM stores
    ORDER BY store_name
""").fetchdf()

# Check that the resources loaded correctly
st.success("Store data and prediction model loaded successfully.")

# Create the customer input section
st.header("Plan Your Express Order")

col1, col2 = st.columns(2)

with col1:
    # Allow the customer to select a store
    selected_store = st.selectbox(
        "Choose a store",
        options=stores["store_id"].tolist(),
        format_func=lambda x: stores.loc[
            stores["store_id"] == x, "store_name"
        ].iloc[0]
    )

    # Allow the customer to select an order date
    selected_date = st.date_input(
        "Select a date",
        value=date(2026, 10, 10)
    )

with col2:
    # Allow the customer to select a time
    selected_time = st.time_input(
        "Select a time",
        value=time(17, 0)
    )

    # Allow the customer to select an order type
    selected_channel = st.radio(
        "Order type",
        options=["curbside", "courier"],
        horizontal=True
    )

# Combine the selected date and time
selected_datetime = datetime.combine(
    selected_date,
    selected_time
)

# Display the selected options
st.write(
    f"Checking availability for **{selected_datetime.strftime('%B %d, %Y at %I:%M %p')}**"
