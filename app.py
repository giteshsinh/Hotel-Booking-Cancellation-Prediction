"""
app.py
------
Hotel Booking Cancellation Prediction Web Application
Backend: Flask Framework
Model: Pre-trained XGBoost Pipeline (models/xgboost_pipeline.joblib)
"""

import os
import datetime
import traceback
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify, flash

# Initialize Flask application
app = Flask(__name__)
app.config["SECRET_KEY"] = "hotel-booking-prediction-secret-key-cse-2026"

# Base directory & model path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgboost_pipeline.joblib")

# Pipeline feature list exactly matching ColumnTransformer feature_names_in_
EXPECTED_COLUMNS = [
    "hotel", "lead_time", "arrival_date_year", "arrival_date_month",
    "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "meal", "country", "market_segment", "distribution_channel",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type",
    "assigned_room_type", "booking_changes", "deposit_type", "agent",
    "days_in_waiting_list", "customer_type", "adr",
    "required_car_parking_spaces", "total_of_special_requests",
    "total_stay_nights", "total_guests", "previous_booking_activity"
]

# Load trained XGBoost pipeline
model_pipeline = None
model_load_error = None

try:
    if os.path.exists(MODEL_PATH):
        model_pipeline = joblib.load(MODEL_PATH)
        print(f"[SUCCESS] Loaded XGBoost pipeline from: {MODEL_PATH}")
    else:
        model_load_error = f"Model file not found at {MODEL_PATH}."
        print(f"[ERROR] {model_load_error}")
except Exception as e:
    model_load_error = f"Failed to load model pipeline: {str(e)}"
    print(f"[ERROR] {model_load_error}")
    traceback.print_exc()


def validate_and_preprocess_inputs(data):
    """
    Validates form/API data and constructs a DataFrame matching
    the exact 31 features expected by the XGBoost pipeline.
    """
    errors = []

    # 1. Hotel
    hotel = data.get("hotel", "City Hotel")
    if hotel not in ["City Hotel", "Resort Hotel"]:
        hotel = "City Hotel"

    # 2. Arrival Date & components
    arrival_date_str = data.get("arrival_date", "").strip()
    if arrival_date_str:
        try:
            arrival_dt = datetime.date.fromisoformat(arrival_date_str)
            arr_year = arrival_dt.year
            arr_month = arrival_dt.strftime("%B")
            arr_day = arrival_dt.day
            arr_week = arrival_dt.isocalendar()[1]
        except ValueError:
            errors.append("Arrival Date format is invalid. Please use YYYY-MM-DD.")
            arr_year = 2017
            arr_month = "August"
            arr_day = 15
            arr_week = 33
    else:
        try:
            arr_year = int(data.get("arrival_date_year", 2017))
            arr_month = data.get("arrival_date_month", "August")
            arr_day = int(data.get("arrival_date_day_of_month", 15))
            arr_week = int(data.get("arrival_date_week_number", 33))
        except (ValueError, TypeError):
            errors.append("Invalid arrival date numeric values.")
            arr_year, arr_month, arr_day, arr_week = 2017, "August", 15, 33

    # 3. Numeric fields validation
    def parse_int_field(field_name, default_val=0, min_val=0, max_val=None):
        val_raw = data.get(field_name, default_val)
        try:
            val = int(val_raw)
            if min_val is not None and val < min_val:
                errors.append(f"'{field_name}' must be at least {min_val}.")
            if max_val is not None and val > max_val:
                errors.append(f"'{field_name}' cannot exceed {max_val}.")
            return val
        except (ValueError, TypeError):
            errors.append(f"'{field_name}' must be a valid integer.")
            return default_val

    def parse_float_field(field_name, default_val=0.0, min_val=0.0):
        val_raw = data.get(field_name, default_val)
        try:
            val = float(val_raw)
            if min_val is not None and val < min_val:
                errors.append(f"'{field_name}' cannot be less than {min_val}.")
            return val
        except (ValueError, TypeError):
            errors.append(f"'{field_name}' must be a valid number.")
            return default_val

    lead_time = parse_int_field("lead_time", default_val=45, min_val=0, max_val=1000)
    stays_weekend = parse_int_field("stays_in_weekend_nights", default_val=1, min_val=0, max_val=60)
    stays_week = parse_int_field("stays_in_week_nights", default_val=2, min_val=0, max_val=100)
    adults = parse_int_field("adults", default_val=2, min_val=0, max_val=60)
    children = parse_int_field("children", default_val=0, min_val=0, max_val=20)
    babies = parse_int_field("babies", default_val=0, min_val=0, max_val=10)
    is_repeated = parse_int_field("is_repeated_guest", default_val=0, min_val=0, max_val=1)
    prev_cancels = parse_int_field("previous_cancellations", default_val=0, min_val=0, max_val=50)
    prev_not_cancels = parse_int_field("previous_bookings_not_canceled", default_val=0, min_val=0, max_val=100)
    booking_changes = parse_int_field("booking_changes", default_val=0, min_val=0, max_val=30)
    agent_id = parse_float_field("agent", default_val=9.0, min_val=0.0)
    waiting_days = parse_int_field("days_in_waiting_list", default_val=0, min_val=0, max_val=400)
    adr = parse_float_field("adr", default_val=100.0, min_val=0.0)
    parking_spaces = parse_int_field("required_car_parking_spaces", default_val=0, min_val=0, max_val=10)
    special_requests = parse_int_field("total_of_special_requests", default_val=0, min_val=0, max_val=10)

    # Business rule: at least 1 guest required
    total_guests = adults + children + babies
    if total_guests < 1:
        errors.append("Invalid guest count: Total guests (Adults + Children + Babies) must be at least 1.")

    # Business rule: stay duration
    total_stay_nights = stays_weekend + stays_week
    if total_stay_nights < 0:
        errors.append("Total stay nights cannot be negative.")

    # Engineered feature: previous booking activity flag
    prev_booking_activity = 1 if (prev_cancels + prev_not_cancels) > 0 else 0

    # Categorical fields
    meal = data.get("meal", "BB")
    country = data.get("country", "PRT").strip().upper() or "PRT"
    market_segment = data.get("market_segment", "Online TA")
    distribution_channel = data.get("distribution_channel", "TA/TO")
    reserved_room_type = data.get("reserved_room_type", "A")
    assigned_room_type = data.get("assigned_room_type", reserved_room_type)
    deposit_type = data.get("deposit_type", "No Deposit")
    customer_type = data.get("customer_type", "Transient")

    if errors:
        return None, errors

    # Assemble row dictionary matching exact training features
    feature_dict = {
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_year": arr_year,
        "arrival_date_month": arr_month,
        "arrival_date_week_number": arr_week,
        "arrival_date_day_of_month": arr_day,
        "stays_in_weekend_nights": stays_weekend,
        "stays_in_week_nights": stays_week,
        "adults": adults,
        "children": children,
        "babies": babies,
        "meal": meal,
        "country": country,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": is_repeated,
        "previous_cancellations": prev_cancels,
        "previous_bookings_not_canceled": prev_not_cancels,
        "reserved_room_type": reserved_room_type,
        "assigned_room_type": assigned_room_type,
        "booking_changes": booking_changes,
        "deposit_type": deposit_type,
        "agent": agent_id,
        "days_in_waiting_list": waiting_days,
        "customer_type": customer_type,
        "adr": adr,
        "required_car_parking_spaces": parking_spaces,
        "total_of_special_requests": special_requests,
        "total_stay_nights": total_stay_nights,
        "total_guests": total_guests,
        "previous_booking_activity": prev_booking_activity,
    }

    # Create DataFrame ordered strictly by EXPECTED_COLUMNS
    df = pd.DataFrame([feature_dict])[EXPECTED_COLUMNS]
    return df, []


def make_prediction(df):
    """
    Executes inference with the loaded XGBoost pipeline.
    Returns prediction label, probabilities, and domain risk analysis.
    """
    if model_pipeline is None:
        raise RuntimeError("Model pipeline is not loaded.")

    # Model inference
    raw_pred = int(model_pipeline.predict(df)[0])
    probabilities = model_pipeline.predict_proba(df)[0]
    prob_not_canceled = float(probabilities[0])
    prob_canceled = float(probabilities[1])

    # Human-readable prediction label
    label = "Cancelled" if raw_pred == 1 else "Not Cancelled"

    # Risk level classification
    if prob_canceled >= 0.65:
        risk_level = "High Cancellation Risk"
        risk_status = "danger"
    elif prob_canceled >= 0.35:
        risk_level = "Moderate Risk"
        risk_status = "warning"
    else:
        risk_level = "Low Cancellation Risk"
        risk_status = "success"

    # Analyze key drivers for human interpretability
    row = df.iloc[0]
    risk_factors = []
    favorable_factors = []

    if row["deposit_type"] == "Non Refund":
        risk_factors.append("Non-Refundable Deposit: Strong historical cancellation correlation in dataset.")
    elif row["deposit_type"] == "Refundable":
        favorable_factors.append("Refundable Deposit: Guests retain flexibility, reducing cancellation panic.")

    if row["lead_time"] > 120:
        risk_factors.append(f"Extended Lead Time ({row['lead_time']} days): High uncertainty window.")
    elif row["lead_time"] <= 14:
        favorable_factors.append(f"Short Lead Time ({row['lead_time']} days): Imminent arrival with firm intent.")

    if row["previous_cancellations"] > 0:
        risk_factors.append(f"Past Cancellations ({row['previous_cancellations']}): Repeat cancellation behavior.")

    if row["required_car_parking_spaces"] > 0:
        favorable_factors.append(f"Car Parking Requested ({row['required_car_parking_spaces']}): Indicates personal travel commitment.")

    if row["total_of_special_requests"] > 0:
        favorable_factors.append(f"Special Requests ({row['total_of_special_requests']}): High guest engagement.")

    if row["is_repeated_guest"] == 1:
        favorable_factors.append("Repeated Guest: Established loyalty with the property.")

    if row["market_segment"] == "Direct":
        favorable_factors.append("Direct Booking: Lowest cancellation rate channel.")

    return {
        "prediction": raw_pred,
        "prediction_label": label,
        "cancellation_probability": prob_canceled,
        "cancellation_percentage": f"{prob_canceled * 100:.1f}%",
        "fulfillment_probability": prob_not_canceled,
        "fulfillment_percentage": f"{prob_not_canceled * 100:.1f}%",
        "risk_level": risk_level,
        "risk_status": risk_status,
        "risk_factors": risk_factors,
        "favorable_factors": favorable_factors,
        "features": row.to_dict()
    }


@app.route("/", methods=["GET", "POST"])
def index():
    prediction_result = None
    form_values = {}
    error_message = None

    if model_load_error:
        error_message = f"Warning: {model_load_error}"

    if request.method == "POST":
        form_values = request.form.to_dict()
        df, errors = validate_and_preprocess_inputs(form_values)

        if errors:
            error_message = " | ".join(errors)
        else:
            try:
                prediction_result = make_prediction(df)
            except Exception as e:
                error_message = f"Prediction Error: {str(e)}"
                traceback.print_exc()

    return render_template(
        "index.html",
        result=prediction_result,
        form_data=form_values,
        error=error_message,
        model_ready=(model_pipeline is not None)
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    REST API endpoint for interactive JavaScript client.
    Supports JSON payloads and standard form-encoded data.
    """
    if model_pipeline is None:
        return jsonify({
            "success": False,
            "error": "Model pipeline is not loaded on server."
        }), 503

    try:
        if request.is_json:
            payload = request.get_json() or {}
        else:
            payload = request.form.to_dict() or {}

        df, errors = validate_and_preprocess_inputs(payload)
        if errors:
            return jsonify({
                "success": False,
                "error": "Validation failed: " + " | ".join(errors),
                "validation_errors": errors
            }), 400

        result = make_prediction(df)
        return jsonify({
            "success": True,
            **result
        }), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": f"Internal prediction error: {str(e)}"
        }), 500


@app.route("/api/health", methods=["GET"])
def health_check():
    """Service health check endpoint."""
    return jsonify({
        "status": "healthy" if model_pipeline is not None else "degraded",
        "model_loaded": model_pipeline is not None,
        "model_path": MODEL_PATH,
        "algorithm": "XGBoost Classifier with ColumnTransformer",
        "features_count": len(EXPECTED_COLUMNS)
    }), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n=======================================================")
    print(f"  HOTEL BOOKING CANCELLATION PREDICTION WEB SERVER")
    print(f"  Running on: http://127.0.0.1:{port}")
    print(f"  Model: models/xgboost_pipeline.joblib")
    print(f"=======================================================\n")
    app.run(host="127.0.0.1", port=port, debug=False)
