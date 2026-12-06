import datetime

import joblib
import streamlit as st

from features import prepare_features

st.set_page_config(page_title="Bike Sharing Predictor", page_icon="🚲", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

.stApp { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1200px; padding-top: 2.5rem; padding-bottom: 3rem; }

/* Bordered containers become dark rounded panels */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #131B17;
    border: 1px solid #22302A !important;
    border-radius: 24px;
}

/* Lime primary button with dark text */
[data-testid="stFormSubmitButton"] button {
    background: #C6F432;
    color: #0B0F0E;
    border: none;
    border-radius: 12px;
    font-weight: 600;
    min-height: 3rem;
}
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stFormSubmitButton"] button:focus {
    background: #d4f75a;
    color: #0B0F0E;
    border: none;
}

/* Result hero */
[data-testid="stVerticalBlockBorderWrapper"]:has(.hero-number) {
    background:
        radial-gradient(circle at 12% 0%, rgba(198, 244, 50, 0.20), transparent 45%),
        linear-gradient(135deg, rgba(255, 255, 255, 0.10), rgba(255, 255, 255, 0.03));
    backdrop-filter: blur(18px) saturate(140%);
    -webkit-backdrop-filter: blur(18px) saturate(140%);
    border: 1px solid rgba(198, 244, 50, 0.45) !important;
    border-radius: 28px;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.15);
    padding: 1.5rem;
}
.pill {
    display: inline-block;
    background: rgba(52, 211, 153, 0.12);
    color: #6EE7B7;
    border-radius: 999px;
    padding: 0.3rem 0.8rem;
    font-size: 0.9rem;
}
.hero-label {
    font-family: 'Space Grotesk', sans-serif;
    color: #E8F0EC;
    font-size: 1.35rem;
    font-weight: 600;
    margin: 1.25rem 0 0.75rem 0;
    padding-left: 0.75rem;
    border-left: 4px solid #C6F432;
}
.hero-number {
    display: inline-block;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3rem !important;
    font-weight: 700;
    line-height: 1;
    color: #C6F432;
    text-shadow: 0 0 30px rgba(198, 244, 50, 0.45);
    margin: 0;
}
.hero-number.empty {
    color: #7F9189;
    text-shadow: none;
}
.hero-hint {
    color: #7F9189;
    margin-top: 1rem;
}

/* Stat tiles */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
}
.stat-tile {
    background: rgba(11, 15, 14, 0.6);
    border: 1px solid #22302A;
    border-radius: 16px;
    padding: 1rem;
}
.stat-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #7F9189;
    margin: 0;
}
.stat-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.5rem;
    font-weight: 600;
    color: #E8F0EC;
    margin: 0.5rem 0 0 0;
}

@media (max-width: 900px) {
    .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero-number { font-size: 4.5rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_files():
    model = joblib.load("best_lgb_model.joblib")
    artifacts = joblib.load("preprocessing_artifacts.joblib")
    return model, artifacts


def stat_tile(label, value):
    return (
        '<div class="stat-tile">'
        f'<p class="stat-label">{label}</p>'
        f'<p class="stat-value">{value}</p>'
        "</div>"
    )


model, artifacts = load_files()

st.title("Bike Sharing Demand Predictor")
st.write(
    "Enter the date, time and weather to predict the number of bikes rented in that hour."
)

# The result hero sits at the top, but it is filled after the form has run.
hero_slot = st.container()

with st.form("prediction_form", border=False):
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Time and Calendar")
            date = st.date_input("Date", datetime.date(2012, 6, 15))
            hr = st.slider("Hour (0-23)", 0, 23, 12)
            holiday = st.selectbox("Public holiday?", ["No", "Yes"])
    with right:
        with st.container(border=True):
            st.subheader("Weather")
            weathersit = st.selectbox(
                "Weather", ["Clear", "Mist", "Light Snow", "Heavy Rain"]
            )
            temp_c = st.slider("Temperature (°C)", -8.0, 39.0, 20.0, 0.5)
            hum_percent = st.slider("Humidity (%)", 0, 100, 50)
            windspeed = st.slider("Wind speed (normalized 0-1)", 0.0, 0.85, 0.20, 0.01)

    submit = st.form_submit_button(
        "Predict Bike Rentals", type="primary", use_container_width=True
    )

if submit:
    input_data = {
        "dteday": date,
        "hr": hr,
        "holiday": holiday,
        "weathersit": weathersit,
        "temp_c": temp_c,
        "hum_percent": hum_percent,
        "windspeed": windspeed,
    }

    features_df = prepare_features(input_data, artifacts)
    prediction = model.predict(features_df)[0]

    # Keep the last result so the hero still shows it after other reruns
    st.session_state["last_result"] = {
        "prediction": max(0, round(float(prediction))),
        "features_df": features_df,
        "date": date,
        "hr": hr,
        "weathersit": weathersit,
        "temp_c": temp_c,
        "hum_percent": hum_percent,
        "windspeed": windspeed,
    }

result = st.session_state.get("last_result")

with hero_slot:
    with st.container(border=True):
        info_col, stats_col = st.columns([5, 7])

        with info_col:
            if result is None:
                st.markdown(
                    '<p class="hero-label">Predicted bike rentals (this hour)</p>'
                    '<p class="hero-number empty">—</p>'
                    '<p class="hero-hint">Set the inputs below and run a prediction.</p>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="pill">✓ Prediction completed!</span>'
                    '<p class="hero-label">Predicted bike rentals (this hour)</p>'
                    f'<p class="hero-number">{result["prediction"]:,}</p>',
                    unsafe_allow_html=True,
                )

        with stats_col:
            if result is None:
                values = ["—", "—", "—", "—"]
            else:
                values = [
                    f"{result['hr']:02d}:00",
                    f"{result['temp_c']:.1f} °C",
                    f"{result['hum_percent']}%",
                    f"{result['windspeed']:.2f}",
                ]
            labels = ["Hour", "Temp", "Humidity", "Wind"]
            tiles = "".join(
                stat_tile(label, value) for label, value in zip(labels, values)
            )
            st.markdown(f'<div class="stat-grid">{tiles}</div>', unsafe_allow_html=True)

details_slot = st.container()

with details_slot:
    if result is not None:
        if result["date"].year > 2012:
            st.warning(
                "The model only knows 2011 and 2012, so this date is treated as 2012. "
                "It cannot know how much the service has grown since."
            )
        if result["weathersit"] == "Heavy Rain":
            st.info(
                "Heavy Rain appeared in only 3 hours of the training data, so this prediction is less reliable."
            )

        with st.expander("See the 26 features sent to the model"):
            st.dataframe(result["features_df"].T.rename(columns={0: "value"}))
