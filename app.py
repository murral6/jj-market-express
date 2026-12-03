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
