# 🚲 Bike Sharing Demand Forecasting

**Predicting hourly bike rentals with machine learning: a Random Forest that cuts the average error from 175 bikes to about 29 (R² ≈ 0.95).**

> End-to-end data science project: messy data → cleaning → EDA → feature engineering → time-aware model comparison → interpretation → demo app.

---

## TL;DR

| | |
|---|---|
| **Problem** | Predict how many bikes will be rented in each hour, so a bike-sharing operator can put the right number of bikes in the right place |
| **Data** | 17,379 hourly records (2011–2012): calendar, weather, rental counts |
| **Final model** | **Random Forest Regressor**, with recent-demand (lag) features |
| **Result** | **R² ≈ 0.95**, average error ≈ 29 bikes/hour (naive baseline: 175) |
| **Validated on** | The **last 20% of the timeline**, which the model never saw (no random shuffling, no leakage) |

---

## Why this project

Too few bikes at a busy station loses customers. Too many bikes at a quiet one wastes money. A reliable hourly demand forecast helps with:

- **Redistribution**: moving bikes before the morning and evening rush
- **Maintenance windows**: servicing bikes in the quietest hours
- **Staffing and planning**: knowing when demand peaks

---

## Results

All models were scored on the same held-out period (the last 20% of the timeline, Aug–Dec 2012). Lower MAE/RMSE is better.

### Forecasting the next hours (uses recent rentals)

| Model | MAE (bikes) | RMSE | R² |
|---|---|---|---|
| Baseline (always predict the average) | 175 | 233 | -0.11 |
| **Random Forest + lag features (final)** | **≈ 29** | **≈ 48** | **≈ 0.95** |

### Planning ahead (weather and calendar only, no recent rentals)

| Model | MAE (bikes) | RMSE | R² |
|---|---|---|---|
| Decision Tree (tuned) | 60.2 | n/a | 0.814 |
| Random Forest (tuned) | 50.3 | 75.2 | 0.884 |
| Gradient Boosting (tuned) | 44.5 | 67.9 | 0.905 |
| LightGBM (tuned) | 42.0 | 64.1 | 0.916 |

**How to read this:** the final model scores higher because it also knows how many bikes were rented in the previous hour and at the same hour yesterday. That is useful information for a short-term forecast. The second table shows what is possible from weather and calendar alone, which is the harder "plan ahead" problem. Reporting both avoids comparing two different tasks as if they were the same.

---

## What drives demand (key insights)

Feature importance was consistent across the Decision Tree, Random Forest and Gradient Boosting models:

- **Time of day is about half of the story** (~47% of importance): demand spikes at **8 a.m. and 5–6 p.m.**
- **Rush hour on working days matters most as a combination** (~15%): on working days, rush hours average about **381 rentals** per hour against **115** at other hours. On weekends and holidays the gap nearly disappears (216 vs 167).
- **Temperature is second** (~14%); weather type and season add little once hour and temperature are known.
- **Year (~8%)** reflects business growth between 2011 and 2012.

---

## Approach

### 1. Data quality (what I found and fixed)
- **48 missing values in 40 rows**, disguised as `?`. Each column was filled from the most reliable source instead of one blanket average:
  - `yr`, `mnth` rebuilt from the date (rule validated first: 0 mismatches)
  - `season`, `holiday`, `workingday` copied from other hours of the same day
  - `weathersit` filled from the neighbouring hour
  - `temp`, `atemp`, `hum`, `windspeed` filled with time interpolation
  - `casual`, `registered` completed from the known total
- **Sensor failure:** humidity was exactly 0 for a whole day (10 Mar 2011). It is physically impossible, so it was treated as missing and re-estimated.
- **Season labels are shifted** in this dataset (`spring` covers 21 Dec–20 Mar). I kept the labels and documented the mapping.
- **Outliers were checked, not blindly removed:** 82% of high-demand hours fall on working days at rush hours, so they are real peaks and were kept.
- 11 automated consistency checks run on the cleaned data.

### 2. Feature engineering (each feature tied to an EDA finding)
Cyclical encoding of hour, month and weekday (so 23:00 and 00:00 are neighbours), rush-hour flag, **rush hour × working day** interaction, weekend flag, time-of-day blocks, and non-linear weather terms. `casual` and `registered` were **dropped from the inputs** because they add up to the target (leakage).

### 3. Honest validation
- **Chronological 80/20 split** (train: Jan 2011–Aug 2012, test: Aug–Dec 2012). No shuffling, because the model must predict the future from the past.
- **Hyperparameter tuning with `GridSearchCV` and 5-fold `TimeSeriesSplit`** on training data only. Models were chosen by cross-validation score, and the test set was used once to report.
- A random split on the same data gives a much higher score (about 0.95 for a plain forest without lag features) and is **not** a fair measure of forecasting skill. I avoided it on purpose.

### 4. Model comparison
Baseline → Decision Tree → Random Forest → Gradient Boosting → LightGBM, with the final forecasting model built by adding lag features to the Random Forest.

---

## Demo app

A Streamlit app turns a few simple inputs (date, hour, holiday, weather, temperature, humidity, wind) into the 26 model features and shows the predicted rentals. The app uses the weather-and-calendar model, since it does not require recent rental counts.

<!-- Add a screenshot or GIF here: ![App screenshot](images/app.png) -->

```bash
streamlit run app.py
```

---

## Project structure

```
├── bike_rental_analysis_preprocessed.ipynb   # EDA + data preprocessing
├── model_building.py                         # model tuning and comparison
├── features.py                               # feature builder used by the app
├── app.py                                    # Streamlit demo
├── preprocessing_artifacts.joblib            # fitted scaler + column lists
├── best_lgb_model.joblib                     # saved model used by the app
├── Dataset.csv                               # raw data
└── README.md
```

## Run it yourself

```bash
pip install pandas numpy scikit-learn lightgbm joblib streamlit matplotlib seaborn
jupyter notebook bike_rental_analysis_preprocessed.ipynb
```

---

## Limitations (and what I would do next)

- **The final model needs recent rental counts.** It is a short-term forecaster, not a tool for planning from a weather forecast alone. For that use case the best model is LightGBM (R² 0.916).
- **The model only knows 2011–2012.** It cannot extrapolate business growth to later years, so it needs regular retraining.
- **The test period (Aug–Dec 2012) is busier than the training period**, so scores describe that period.
- **Wind speed unit and the temperature scaling** follow the dataset documentation; the wind unit is not stated clearly.
- **Next steps:** add lag features to LightGBM, use real weather forecasts as inputs, add SHAP explanations, and deploy the app online.

---

## Skills demonstrated

Data cleaning and validation · exploratory data analysis · feature engineering · time-series-aware validation · hyperparameter tuning · model comparison and interpretation · avoiding data leakage · Streamlit deployment · scikit-learn · LightGBM · pandas

---

## Author

**Shubham Sunil Hande**
GitHub: [shubhamh131](https://github.com/shubhamh131) · LinkedIn: [shubham-hande](https://linkedin.com/in/shubham-hande-38937834b)
