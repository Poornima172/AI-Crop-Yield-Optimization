
import os
import json
from pathlib import Path
from io import BytesIO
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

import joblib
import numpy as np
import pandas as pd

from PIL import Image, ImageStat, UnidentifiedImageError
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
DATASET_PATH = BASE_DIR / "dataset" / "crop_yield" / "validated_crop_yield.csv"
MODEL_PATH = BASE_DIR / "backend" / "models" / "best_crop_yield_model.pkl"

load_dotenv(BASE_DIR / ".env")

FEATURES = [
    "state",
    "district",
    "crop",
    "season",
    "year_start",
    "area"
]

app = Flask(__name__)


# ==================================================
# 2. LOAD MODEL AND DATASET
# ==================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

model = joblib.load(MODEL_PATH)
dataset = pd.read_csv(DATASET_PATH)

required_columns = {
    "state", "district", "crop", "season", "year_start", "area"
}

missing_columns = required_columns - set(dataset.columns)

if missing_columns:
    raise ValueError(f"Dataset missing columns: {sorted(missing_columns)}")

dataset["year_start"] = pd.to_numeric(
    dataset["year_start"], errors="coerce"
)

dataset = dataset.dropna(subset=list(required_columns))

states = sorted(dataset["state"].astype(str).str.strip().unique().tolist())
crops = sorted(dataset["crop"].astype(str).str.strip().unique().tolist())
seasons = sorted(dataset["season"].astype(str).str.strip().unique().tolist())

districts_by_state = {}

for state in states:
    state_rows = dataset[
        dataset["state"].astype(str).str.strip() == state
    ]

    districts_by_state[state] = sorted(
        state_rows["district"].astype(str).str.strip().unique().tolist()
    )

MIN_YEAR = int(dataset["year_start"].min())
MAX_YEAR = int(dataset["year_start"].max())

print("AgriVision AI model loaded successfully.")
print(f"Available states: {len(states)}")
print(f"Available crops: {len(crops)}")
print(f"Historical dataset years: {MIN_YEAR}-{MAX_YEAR}")


# ==================================================
# 3. FRONTEND ROUTES
# ==================================================

@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def frontend_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


# ==================================================
# 4. HEALTH CHECK
# ==================================================

@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "success",
        "message": "AgriVision AI API is running.",
        "application": "AgriVision AI",
        "model": "RandomForestRegressor",
        "model_loaded": True,
        "dataset_years": {
            "minimum": MIN_YEAR,
            "maximum": MAX_YEAR
        },
        "prediction_type": "Historical-data-based yield estimate",
        "version": "2.1.0"
    })


# ==================================================
# 5. DROPDOWN OPTIONS
# ==================================================

@app.route("/api/options", methods=["GET"])
def get_options():
    return jsonify({
        "status": "success",
        "states": states,
        "districts_by_state": districts_by_state,
        "crops": crops,
        "seasons": seasons,
        "year_min": MIN_YEAR,
        "year_max": MAX_YEAR
    })


# ==================================================
# 6. CROP YIELD PREDICTION
# ==================================================

@app.route("/api/predict", methods=["POST"])
def predict_yield():

    if not request.is_json:
        return jsonify({
            "status": "error",
            "message": "Request must contain JSON data."
        }), 400

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "status": "error",
            "message": "Invalid JSON request."
        }), 400

    missing_fields = [
        field for field in FEATURES
        if field not in data or data[field] is None
    ]

    if missing_fields:
        return jsonify({
            "status": "error",
            "message": "Missing required fields.",
            "missing_fields": missing_fields
        }), 400

    state = str(data["state"]).strip()
    district = str(data["district"]).strip()
    crop = str(data["crop"]).strip()
    season = str(data["season"]).strip()

    if state not in states:
        return jsonify({
            "status": "error",
            "message": "Please select a valid state."
        }), 400

    if district not in districts_by_state.get(state, []):
        return jsonify({
            "status": "error",
            "message": "The selected district does not belong to this state."
        }), 400

    if crop not in crops:
        return jsonify({
            "status": "error",
            "message": "Please select a valid crop."
        }), 400

    if season not in seasons:
        return jsonify({
            "status": "error",
            "message": "Please select a valid season."
        }), 400

    try:
        year_value = float(data["year_start"])
        area = float(data["area"])

        if not np.isfinite(year_value) or not year_value.is_integer():
            raise ValueError()

        year_start = int(year_value)

        if not np.isfinite(area):
            raise ValueError()

    except (TypeError, ValueError, OverflowError):
        return jsonify({
            "status": "error",
            "message": "Year and area must be valid numbers."
        }), 400

    if not MIN_YEAR <= year_start <= MAX_YEAR:
        return jsonify({
            "status": "error",
            "message": f"Year must be between {MIN_YEAR} and {MAX_YEAR}."
        }), 400

    if area <= 0 or area > 10000000:
        return jsonify({
            "status": "error",
            "message": "Area must be greater than 0 and within the supported limit."
        }), 400

    input_data = pd.DataFrame([{
        "state": state,
        "district": district,
        "crop": crop,
        "season": season,
        "year_start": year_start,
        "area": area
    }], columns=FEATURES)

    try:
        predicted_yield = float(model.predict(input_data)[0])

        if not np.isfinite(predicted_yield):
            raise ValueError("Model returned a non-finite prediction.")

        predicted_yield = max(0.0, predicted_yield)
        estimated_production = predicted_yield * area

        return jsonify({
            "status": "success",
            "message": "Crop yield estimate generated successfully.",
            "prediction": {
                "state": state,
                "district": district,
                "crop": crop,
                "season": season,
                "year": year_start,
                "area_hectares": round(area, 2),
                "predicted_yield_tonnes_per_hectare": round(predicted_yield, 4),
                "estimated_production_tonnes": round(estimated_production, 4)
            },
            "model_information": {
                "algorithm": "Random Forest Regressor",
                "training_years": "1998-2009",
                "dataset_years": f"{MIN_YEAR}-{MAX_YEAR}",
                "prediction_scope": "Historical-data-based estimate",
                "warning": (
                    "This model uses historical agricultural data. "
                    "It is not validated for current-year forecasting "
                    "or soil and weather-based predictions."
                )
            }
        })

    except Exception:
        app.logger.exception("Prediction failed")

        return jsonify({
            "status": "error",
            "message": "Unable to generate prediction."
        }), 500


# ==================================================
# 7. LIVE WEATHER API
# ==================================================

@app.route("/api/weather", methods=["GET"])
def get_weather():

    city = request.args.get("city", "").strip()
    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return jsonify({
            "status": "error",
            "message": "Weather API key is not configured."
        }), 500

    if not city:
        return jsonify({
            "status": "error",
            "message": "Please enter a city name."
        }), 400

    params = urlencode({
        "q": city,
        "appid": api_key,
        "units": "metric"
    })

    url = f"https://api.openweathermap.org/data/2.5/weather?{params}"

    try:
        with urlopen(url, timeout=15) as response:
            weather_data = json.loads(response.read().decode("utf-8"))

        weather = weather_data["weather"][0]

        return jsonify({
            "status": "success",
            "city": weather_data["name"],
            "country": weather_data["sys"]["country"],
            "temperature_c": round(weather_data["main"]["temp"], 1),
            "feels_like_c": round(weather_data["main"]["feels_like"], 1),
            "humidity_percent": weather_data["main"]["humidity"],
            "wind_speed_mps": weather_data["wind"]["speed"],
            "description": weather["description"].title(),
            "icon": weather["icon"]
        }), 200

    except HTTPError as error:

        if error.code == 404:
            message = "City not found. Please check the city name."
        elif error.code == 401:
            message = "API key is invalid or not activated yet."
        elif error.code == 429:
            message = "Weather API request limit reached."
        else:
            message = f"Weather service error: {error.code}."

        return jsonify({
            "status": "error",
            "message": message
        }), error.code

    except URLError:
        return jsonify({
            "status": "error",
            "message": "Unable to connect to the weather service."
        }), 503

    except (KeyError, IndexError, ValueError):
        return jsonify({
            "status": "error",
            "message": "Unexpected weather data received."
        }), 502


# ==================================================
# 8. SOIL IMAGE ANALYSIS
# ==================================================

@app.route("/api/soil/analyze", methods=["POST"])
def analyze_soil():

    if "image" not in request.files:
        return jsonify({
            "status": "error",
            "message": "Please upload a soil image."
        }), 400

    uploaded_file = request.files["image"]

    if not uploaded_file.filename:
        return jsonify({
            "status": "error",
            "message": "No image selected."
        }), 400

    try:
        image_bytes = uploaded_file.read(8 * 1024 * 1024 + 1)

        if len(image_bytes) > 8 * 1024 * 1024:
            return jsonify({
                "status": "error",
                "message": "Image must be smaller than 8 MB."
            }), 400

        if not image_bytes:
            return jsonify({
                "status": "error",
                "message": "Uploaded image is empty."
            }), 400

        with Image.open(BytesIO(image_bytes)) as check_image:
            check_image.verify()

        with Image.open(BytesIO(image_bytes)) as original_image:
            original_image = original_image.convert("RGB")
            original_image.thumbnail((256, 256))

            image_width, image_height = original_image.size

            rgb_stats = ImageStat.Stat(original_image)
            red, green, blue = rgb_stats.mean

            brightness = (
                0.299 * red +
                0.587 * green +
                0.114 * blue
            )

            hsv_image = original_image.convert("HSV")
            saturation = ImageStat.Stat(
                hsv_image.getchannel("S")
            ).mean[0]

        if red > green * 1.15 and red > blue * 1.15:
            colour_observation = "Reddish appearance"
        elif brightness < 85:
            colour_observation = "Dark appearance"
        elif brightness > 175:
            colour_observation = "Light appearance"
        else:
            colour_observation = "Brown or mixed appearance"

        if saturation < 35:
            colour_variation = "Low colour saturation"
        elif saturation < 80:
            colour_variation = "Moderate colour saturation"
        else:
            colour_variation = "High colour saturation"

        return jsonify({
            "status": "success",
            "message": "Soil image visually analyzed successfully.",
            "analysis": {
                "image_width": image_width,
                "image_height": image_height,
                "average_rgb": {
                    "red": round(red, 2),
                    "green": round(green, 2),
                    "blue": round(blue, 2)
                },
                "brightness": round(brightness, 2),
                "saturation": round(saturation, 2),
                "colour_observation": colour_observation,
                "colour_variation": colour_variation
            },
            "limitations": (
                "This is basic image-based visual analysis, not a trained "
                "soil classification model. It cannot reliably determine "
                "soil texture, pH, NPK nutrients, moisture, or fertility. "
                "Laboratory testing is required for those measurements."
            )
        }), 200

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify({
            "status": "error",
            "message": "Invalid or unsupported image. Please upload a valid photograph."
        }), 400

    except Exception:
        app.logger.exception("Soil image analysis failed")

        return jsonify({
            "status": "error",
            "message": "Unable to analyze the uploaded image."
        }), 500


# ==================================================
# 9. HISTORICAL CROP RECOMMENDATIONS
# ==================================================

@app.route("/api/recommendations", methods=["GET"])
def get_crop_recommendations():

    state = request.args.get("state", "").strip()
    district = request.args.get("district", "").strip()
    season = request.args.get("season", "").strip()

    # Validate required inputs
    if not state or not district or not season:
        return jsonify({
            "status": "error",
            "message": "Please provide state, district and season."
        }), 400

    if state not in states:
        return jsonify({
            "status": "error",
            "message": "Please select a valid state."
        }), 400

    if district not in districts_by_state.get(state, []):
        return jsonify({
            "status": "error",
            "message": "Invalid district for the selected state."
        }), 400

    if season not in seasons:
        return jsonify({
            "status": "error",
            "message": "Please select a valid season."
        }), 400

    try:
        # Filter historical records for the selected location and season
        filtered_data = dataset[
            (dataset["state"].astype(str).str.strip() == state) &
            (dataset["district"].astype(str).str.strip() == district) &
            (dataset["season"].astype(str).str.strip() == season)
        ].copy()

        if filtered_data.empty:
            return jsonify({
                "status": "success",
                "message": "No historical crop records found for this selection.",
                "recommendations": []
            }), 200

        # Ensure yield values are numeric
        filtered_data["yield"] = pd.to_numeric(
            filtered_data["yield"],
            errors="coerce"
        )

        filtered_data = filtered_data.dropna(subset=["yield"])

        # Summarize historical performance for each crop
        crop_summary = (
            filtered_data.groupby("crop")
            .agg(
                median_yield=("yield", "median"),
                average_yield=("yield", "mean"),
                record_count=("yield", "count"),
                first_year=("year_start", "min"),
                last_year=("year_start", "max")
            )
            .reset_index()
        )

        # Avoid ranking crops with too few historical observations
        crop_summary = crop_summary[
            crop_summary["record_count"] >= 3
        ]

        crop_summary = crop_summary.sort_values(
            by=["median_yield", "record_count"],
            ascending=[False, False]
        ).head(5)

        recommendations = []

        for _, row in crop_summary.iterrows():
            recommendations.append({
                "crop": str(row["crop"]),
                "historical_median_yield": round(
                    float(row["median_yield"]), 2
                ),
                "historical_average_yield": round(
                    float(row["average_yield"]), 2
                ),
                "historical_records": int(row["record_count"]),
                "first_year": int(row["first_year"]),
                "last_year": int(row["last_year"]),
                "yield_unit": "tonnes per hectare"
            })

        return jsonify({
            "status": "success",
            "message": "Historical crop performance analysis completed.",
            "location": {
                "state": state,
                "district": district,
                "season": season
            },
            "dataset_years": f"{MIN_YEAR}-{MAX_YEAR}",
            "recommendations": recommendations,
            "method": (
                "Crops are ranked by historical median yield "
                "for the selected district and season. "
                "At least three historical records are required."
            ),
            "limitation": (
                "These are historical performance suggestions, "
                "not scientifically validated crop suitability predictions. "
                "The ranking does not account for crop prices, costs, "
                "soil nutrients, irrigation, or current weather. "
                "Yield values also differ naturally between crop types."
            )
        }), 200

    except Exception:
        app.logger.exception("Crop recommendation analysis failed")

        return jsonify({
            "status": "error",
            "message": "Unable to generate crop recommendations."
        }), 500

# ==================================================
# 9. RUN APPLICATION
# ==================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
