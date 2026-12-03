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
)

# Display the store activity dashboard
st.header("Current Store Activity")

# Retrieve orders placed at the selected store and date, up to the selected time
activity_orders = con.execute("""
    SELECT
        order_id,
        placed_ts,
        ready_ts,
        pickup_ts,
        cancel_ts
    FROM orders_clean
    WHERE store_id = ?
      AND CAST(placed_ts AS DATE) = ?
      AND placed_ts <= ?
""", [selected_store, selected_date, selected_datetime]).fetchdf()

# Convert timestamp columns to datetime
timestamp_columns = ["placed_ts", "ready_ts", "pickup_ts", "cancel_ts"]

for column in timestamp_columns:
    activity_orders[column] = pd.to_datetime(activity_orders[column])

# Set the beginning of the activity window
opening_time = datetime.combine(selected_date, time(8, 0))

# Check whether the selected time is before the recorded opening time
if selected_datetime < opening_time:

    st.info(
        "This store has not opened yet. Store activity is unavailable "
        "for the selected time."
    )

else:

    # Create 15-minute intervals from opening until the selected time
    time_points = pd.date_range(
        start=opening_time,
        end=selected_datetime,
        freq="15min"
    )

    # Calculate orders placed and open orders at each interval
    activity_data = []

    for current_time in time_points:

        # Count orders placed during the previous 15 minutes
        interval_start = current_time - timedelta(minutes=15)

        orders_placed = activity_orders[
            (activity_orders["placed_ts"] > interval_start) &
            (activity_orders["placed_ts"] <= current_time)
        ].shape[0]

        # Determine which orders are still open
        completion_time = activity_orders["ready_ts"].fillna(
            activity_orders["pickup_ts"]
        )

        open_orders = activity_orders[
            (activity_orders["placed_ts"] <= current_time) &
            (completion_time.isna() | (completion_time > current_time)) &
            (activity_orders["cancel_ts"].isna() |
             (activity_orders["cancel_ts"] > current_time))
        ].shape[0]

        activity_data.append({
            "time": current_time,
            "orders_placed": orders_placed,
            "open_orders": open_orders
        })

    # Convert results into a DataFrame
    activity_df = pd.DataFrame(activity_data)

    # Plot orders placed and open orders
    activity_chart = px.line(
        activity_df,
        x="time",
        y=["orders_placed", "open_orders"],
        title="Store Activity: Orders Placed and Open Orders",
        labels={
            "time": "Time",
            "value": "Number of Orders",
            "variable": "Activity"
        },
        markers=True
    )

    st.plotly_chart(activity_chart, use_container_width=True)

# Display the predicted wait-time section
st.header("Your Estimated Wait Time")

# Check whether the selected hour has historical staffing records
staffing_available = con.execute("""
    SELECT COUNT(*)
    FROM staffing
    WHERE store_id = ?
      AND date = ?
      AND hour = ?
""", [
    selected_store,
    selected_date,
    selected_datetime.hour
]).fetchone()[0] > 0

# Display a message if the store is outside its recorded operating hours
if not staffing_available:
    st.info(
        "This store is currently outside its recorded operating hours. "
        "A wait-time estimate is unavailable for this time."
    )

# Retrieve the number of pickers scheduled at the selected time
staffing_row = con.execute("""
    SELECT pickers_scheduled
    FROM staffing
    WHERE store_id = ?
      AND date = ?
      AND hour = ?
    LIMIT 1
""", [
    selected_store,
    selected_date,
    selected_datetime.hour
]).fetchone()

# Retrieve the weather conditions at the selected time
weather_row = con.execute("""
    SELECT temp_c, precip_mm
    FROM weather
    WHERE date = ?
      AND hour = ?
    LIMIT 1
""", [
    selected_date,
    selected_datetime.hour
]).fetchone()

# Retrieve typical basket characteristics from previously placed orders
basket = con.execute("""
    SELECT
        MEDIAN(n_items),
        MEDIAN(n_frozen),
        MEDIAN(basket_value)
    FROM orders_clean
    WHERE store_id = ?
      AND placed_ts <= ?
""", [
    selected_store,
    selected_datetime
]).fetchone()


# Generate a prediction if all required information is available
if staffing_row and weather_row and basket and all(
    value is not None for value in [*staffing_row, *weather_row, *basket]
):

    # Set the promised preparation time based on order type
    promised_minutes = 45 if selected_channel == "curbside" else 35

    # Create the input features for a new order
    prediction_input = pd.DataFrame([{
        "n_items": basket[0],
        "n_frozen": basket[1],
        "basket_value": basket[2],
        "minutes_since_placement": 0,
        "minutes_until_promise": promised_minutes,
        "picking_started": 0,
        "minutes_since_picking": 0,
        "pickers_scheduled": staffing_row[0],
        "temp_c": weather_row[0],
        "precip_mm": weather_row[1],
        "channel": selected_channel
    }])

    # Predict the remaining time until pickup
    predicted_wait = pickup_model.predict(prediction_input)[0]

    # Calculate the approximate 90% prediction range
    lower_wait = max(0, predicted_wait - 10.94)
    upper_wait = max(0, predicted_wait + 11.33)

    # Display the predicted wait-time range
    st.subheader(
        f"{round(lower_wait)}–{round(upper_wait)} minutes"
    )

    st.caption(
        f"Estimated wait: {round(predicted_wait)} minutes. "
        "The range reflects historical model prediction errors."
    )

elif staffing_available:
    st.warning(
        "Prediction unavailable. Historical staffing, weather, "
        "or order information is missing for this selection."
    )
    
