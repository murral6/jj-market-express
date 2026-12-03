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
