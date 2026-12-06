import numpy as np
import pandas as pd


def prepare_features(input_data, artifacts):
    """Turn the 7 raw form inputs into the 26 scaled columns the model was trained on."""

    # ---- 1) Raw inputs ----
    date = pd.to_datetime(input_data["dteday"])
    hr = int(input_data["hr"])
    holiday = 1 if input_data["holiday"] == "Yes" else 0

    # Convert user units to the model's 0-1 units
    temp = (input_data["temp_c"] + 8) / 47  # UCI min-max: t_min = -8, t_max = 39
    hum = input_data["hum_percent"] / 100
    windspeed = input_data["windspeed"]  # already the 0-1 value

    # ---- 2) Calendar features ----
    yr = min(max(date.year - 2011, 0), 1)  # model only knows 2011 (0) and 2012 (1)
    mnth = date.month
    weekday = (date.dayofweek + 1) % 7  # dataset convention: 0 = Sunday

    month_day = (date.month, date.day)
    if month_day >= (12, 21) or month_day <= (3, 20):
        season = "spring"  # the dataset's label (21 Dec - 20 Mar)
    elif month_day <= (6, 20):
        season = "summer"
    elif month_day <= (9, 22):
        season = "fall"
    else:
        season = "winter"

    is_weekend = int(weekday in (0, 6))
    workingday = int(not is_weekend and not holiday)

    # ---- 3) Hour features ----
    if hr <= 5:
        time_period = "Night"
    elif hr <= 10:
        time_period = "Morning"
    elif hr <= 15:
        time_period = "Afternoon"
    elif hr <= 19:
        time_period = "Evening"
    else:
        time_period = "Late Night"

    is_rush_hour = int(hr in (7, 8, 9, 16, 17, 18, 19))
    rush_hour_workingday = workingday * is_rush_hour

    # ---- 4) Collect everything in one dictionary ----
    features = {
        "yr": yr,
        "hr": hr,
        "holiday": holiday,
        "workingday": workingday,
        "weathersit": artifacts["weather_order"][input_data["weathersit"]],
        "temp": temp,
        "hum": hum,
        "windspeed": windspeed,
        "is_weekend": is_weekend,
        "hr_sin": np.sin(2 * np.pi * hr / 24),
        "hr_cos": np.cos(2 * np.pi * hr / 24),
        "mnth_sin": np.sin(2 * np.pi * (mnth - 1) / 12),
        "mnth_cos": np.cos(2 * np.pi * (mnth - 1) / 12),
        "weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "is_rush_hour": is_rush_hour,
        "rush_hour_workingday": rush_hour_workingday,
        "temp_squared": temp * temp,
        "temp_hum_interaction": temp * hum,
    }

    # One-hot columns (the dropped categories are "fall" and "Afternoon")
    for value in ["spring", "summer", "winter"]:
        features[f"season_{value}"] = int(season == value)

    for value in ["Evening", "Late Night", "Morning", "Night"]:
        features[f"time_period_{value.replace(' ', '_')}"] = int(time_period == value)

    # ---- 5) Exact column order, then scaling ----
    df = pd.DataFrame([features]).reindex(columns=artifacts["feature_columns"])
    if df.isna().any().any():
        missing = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Missing features: {missing}")

    df[artifacts["scale_columns"]] = artifacts["scaler"].transform(
        df[artifacts["scale_columns"]]
    )
    return df
