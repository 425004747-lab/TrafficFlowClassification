import os
import random
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "traffic_classification_model.joblib")
DATA_PATH = os.path.join(BASE_DIR, "Traffic_Cleaned.csv")

st.set_page_config(
    page_title="Urban Traffic Condition Classification",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background: #101720;
    color: #ffffff;
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

[data-testid="stSidebar"] {
    background: #151f2b;
    border-right: 1px solid #344354;
    min-width: 390px;
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding: 1rem;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
    color: #ffffff;
}

[data-testid="stSidebar"] label {
    font-size: 1.08rem !important;
    font-weight: 750 !important;
}

[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
    color: #ffffff !important;
    background: #263545 !important;
    font-size: 1.2rem !important;
    font-weight: 800 !important;
    border: 1px solid #647b91 !important;
}

[data-testid="stSidebar"] [data-testid="stNumberInput"] button {
    background: #34495e !important;
    color: #ffffff !important;
    border: 1px solid #647b91 !important;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] div {
    font-size: 1.08rem !important;
}

/* Black font color for Observation time input */
[data-testid="stSidebar"] [data-testid="stTimeInput"],
[data-testid="stSidebar"] [data-testid="stTimeInput"] *,
[data-testid="stSidebar"] [data-testid="stTimeInput"] input,
[data-testid="stSidebar"] [data-testid="stTimeInput"] span,
[data-testid="stSidebar"] [data-testid="stTimeInput"] div {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    font-size: 1.15rem !important;
    font-weight: 800 !important;
}

[data-testid="stSidebar"] [data-testid="stTimeInput"] div[data-baseweb="input"] {
    background-color: #ffffff !important;
    border: 1px solid #647b91 !important;
    border-radius: 8px !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #d4e2ef !important;
    font-size: 1rem !important;
}

[data-testid="stSidebar"] [data-testid="stForm"] {
    border: 1px solid #53687d;
    border-radius: 12px;
    padding: 1rem;
    background: #172330;
}

[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button {
    background: #258be8 !important;
    color: #ffffff !important;
    font-size: 1.1rem !important;
    font-weight: 800 !important;
    min-height: 3rem;
    border: none !important;
}

[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button p {
    color: #ffffff !important;
}

.sidebar-heading {
    color: #ffffff !important;
    font-size: 1.65rem !important;
    font-weight: 900 !important;
    margin: 0 0 .5rem 0;
    line-height: 1.4;
}

.sidebar-subheading {
    color: #ffffff !important;
    font-size: 1.3rem !important;
    font-weight: 850 !important;
    margin: 1.2rem 0 .8rem 0;
}

.sidebar-description {
    color: #c5d7e8 !important;
    font-size: 1rem !important;
    line-height: 1.5;
    margin-bottom: 1rem;
}

.input-note {
    color: #c5d7e8 !important;
    font-size: .92rem !important;
    line-height: 1.5;
    margin: -.4rem 0 .8rem 0;
}

.hero {
    padding: 1.2rem 1.4rem;
    border: 1px solid #344354;
    border-radius: 15px;
    background: linear-gradient(120deg,#182635,#111923);
    margin-bottom: 1rem;
}

.hero h1 {
    color: #ffffff !important;
    font-size: 1.8rem;
    font-weight: 850;
    margin: 0;
}

.hero p {
    color: #c4d5e5 !important;
    margin-top: .5rem;
    font-size: 1rem;
}

.panel {
    background: #151f2b;
    border: 1px solid #344354;
    border-radius: 14px;
    padding: 1rem;
    margin-bottom: 1rem;
}

.panel-title {
    color: #ffffff !important;
    font-size: 1.2rem;
    font-weight: 850;
    margin-bottom: .5rem;
}

.small-note {
    color: #c4d5e5 !important;
    font-size: .9rem;
}

.metric {
    background: #151f2b;
    border: 1px solid #344354;
    border-radius: 12px;
    padding: .9rem 1rem;
    min-height: 100px;
}

.metric-label {
    color: #d4e2ef !important;
    font-size: 1rem;
    font-weight: 750;
}

.metric-value {
    color: #ffffff !important;
    font-size: 1.8rem;
    font-weight: 900;
}

.metric-sub {
    color: #c4d5e5 !important;
    font-size: .88rem;
    margin-top: .25rem;
}

.stButton button,
.stDownloadButton button {
    font-weight: 800 !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #344354;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model = load_model()
data = load_data()

classes = list(model.named_steps["classifier"].classes_)

class_colors = {
    "low": "#23c98a",
    "normal": "#e7bd4b",
    "medium": "#e7bd4b",
    "high": "#f28b42",
    "heavy": "#ef5b68"
}

def get_class_color(value):
    return class_colors.get(str(value).lower(), "#5aa8f0")

st.markdown("""
<div class="hero">
    <h1>Urban Traffic Condition Classification</h1>
    <p>Historical traffic dataset · Virtual sensor simulation · Random Forest classifier</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown(
        '<div class="sidebar-heading">🚦 Traffic Input</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-description">Enter a traffic observation to classify the traffic condition.</div>',
        unsafe_allow_html=True
    )

    with st.form("traffic_input_form"):
        day = st.selectbox(
            "Day of the week",
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday"
            ]
        )

        st.markdown(
            '<div class="input-note">Select the weekday of the observation.</div>',
            unsafe_allow_html=True
        )

        time_value = st.time_input(
            "Observation time",
            value=datetime.strptime("08:00 AM", "%I:%M %p").time(),
            step=900
        )

        st.markdown(
            '<div class="input-note">Time when the traffic was observed.</div>',
            unsafe_allow_html=True
        )

        date_value = st.number_input(
            "Day of month",
            min_value=1,
            max_value=31,
            value=10,
            step=1
        )

        st.markdown(
            '<div class="input-note">Enter the day number from 1 to 31.</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="sidebar-subheading">🚗 Vehicle Counts</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:
            car_count = st.number_input(
                "Car count",
                min_value=0,
                max_value=500,
                value=50,
                step=1
            )

            bus_count = st.number_input(
                "Bus count",
                min_value=0,
                max_value=200,
                value=5,
                step=1
            )

        with col2:
            bike_count = st.number_input(
                "Motorcycle count",
                min_value=0,
                max_value=300,
                value=10,
                step=1
            )

            truck_count = st.number_input(
                "Truck count",
                min_value=0,
                max_value=200,
                value=5,
                step=1
            )

        submitted = st.form_submit_button(
            "Record & Classify Now",
            type="primary",
            use_container_width=True
        )

vehicle_total = int(
    car_count + bike_count + bus_count + truck_count
)

input_row = pd.DataFrame([{
    "CarCount": int(car_count),
    "BikeCount": int(bike_count),
    "BusCount": int(bus_count),
    "TruckCount": int(truck_count),
    "Date": int(date_value),
    "Hour": int(time_value.hour),
    "Day of the week": day
}])

prediction = model.predict(input_row)[0]
probabilities = model.predict_proba(input_row)[0]

probability_map = dict(zip(classes, probabilities))
confidence = float(max(probabilities))

if "observations" not in st.session_state:
    st.session_state.observations = []

if submitted:
    st.session_state.observations.insert(0, {
        "Recorded at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Day of week": day,
        "Observation time": time_value.strftime("%I:%M %p"),
        "Day of month": int(date_value),
        "Cars": int(car_count),
        "Motorcycles": int(bike_count),
        "Buses": int(bus_count),
        "Trucks": int(truck_count),
        "Total vehicles": vehicle_total,
        "Predicted traffic": str(prediction).title(),
        "Confidence": f"{confidence:.1%}"
    })

    st.toast(
        f"Classified as {str(prediction).title()} traffic",
        icon="🚦"
    )

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(
        f'<div class="metric"><div class="metric-label">Vehicle Count</div><div class="metric-value">{vehicle_total:,}</div><div class="metric-sub">Total vehicles entered</div></div>',
        unsafe_allow_html=True
    )

with m2:
    st.markdown(
        f'<div class="metric"><div class="metric-label">Model Confidence</div><div class="metric-value">{confidence:.1%}</div><div class="metric-sub">Highest class probability</div></div>',
        unsafe_allow_html=True
    )

with m3:
    st.markdown(
        f'<div class="metric"><div class="metric-label">Dataset Records</div><div class="metric-value">{len(data):,}</div><div class="metric-sub">Cleaned traffic observations</div></div>',
        unsafe_allow_html=True
    )

with m4:
    st.markdown(
        f'<div class="metric"><div class="metric-label">Traffic Prediction</div><div class="metric-value" style="color:{get_class_color(prediction)}">{str(prediction).title()}</div><div class="metric-sub">Classification result</div></div>',
        unsafe_allow_html=True
    )

car_svg = """
<svg viewBox="0 0 72 40">
<rect x="5" y="15" width="61" height="18" rx="6" fill="#4b9fe8" stroke="#d9e9f7" stroke-width="1.5"/>
<path d="M17 15 L24 6 H47 L56 15 Z" fill="#a9d7f5" stroke="#d9e9f7" stroke-width="1.2"/>
<rect x="27" y="8" width="17" height="6" rx="1.5" fill="#263b4c"/>
<circle cx="19" cy="33" r="6" fill="#10151b" stroke="#aebbc7" stroke-width="2"/>
<circle cx="53" cy="33" r="6" fill="#10151b" stroke="#aebbc7" stroke-width="2"/>
</svg>
"""

bus_svg = """
<svg viewBox="0 0 116 42">
<rect x="3" y="5" width="108" height="31" rx="5" fill="#e7bd4b" stroke="#fff0b6" stroke-width="1.5"/>
<rect x="10" y="10" width="17" height="13" rx="2" fill="#263b4c"/>
<rect x="31" y="10" width="17" height="13" rx="2" fill="#263b4c"/>
<rect x="52" y="10" width="17" height="13" rx="2" fill="#263b4c"/>
<rect x="73" y="10" width="17" height="13" rx="2" fill="#263b4c"/>
<rect x="94" y="10" width="10" height="13" rx="2" fill="#263b4c"/>
<circle cx="24" cy="36" r="5" fill="#10151b" stroke="#b8c2cb" stroke-width="2"/>
<circle cx="89" cy="36" r="5" fill="#10151b" stroke="#b8c2cb" stroke-width="2"/>
</svg>
"""

truck_svg = """
<svg viewBox="0 0 108 42">
<rect x="3" y="7" width="68" height="26" rx="3" fill="#ef6d9b" stroke="#ffd3e1" stroke-width="1.5"/>
<rect x="73" y="15" width="29" height="18" rx="3" fill="#a9b9c8" stroke="#e7eef5" stroke-width="1.5"/>
<path d="M79 15 L88 7 H97 L102 15 Z" fill="#c9d8e5" stroke="#e7eef5" stroke-width="1.2"/>
<rect x="88" y="10" width="8" height="5" rx="1" fill="#263b4c"/>
<circle cx="24" cy="34" r="6" fill="#10151b" stroke="#b8c2cb" stroke-width="2"/>
<circle cx="82" cy="34" r="6" fill="#10151b" stroke="#b8c2cb" stroke-width="2"/>
<circle cx="98" cy="34" r="6" fill="#10151b" stroke="#b8c2cb" stroke-width="2"/>
</svg>
"""

bike_svg = """
<svg viewBox="0 0 58 42">
<circle cx="12" cy="31" r="9" fill="none" stroke="#c8d4df" stroke-width="3"/>
<circle cx="47" cy="31" r="9" fill="none" stroke="#c8d4df" stroke-width="3"/>
<path d="M12 31 L23 18 L34 31 L18 31 L27 14 L38 14 L47 31" fill="none" stroke="#8b7cf6" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M26 14 H37 L42 18 H31 Z" fill="#8b7cf6"/>
<circle cx="29" cy="8" r="5" fill="#f1c6a8"/>
<path d="M24 9 Q24 1 32 3 L36 8 Z" fill="#8b7cf6"/>
</svg>
"""

vehicle_svgs = {
    "car": car_svg,
    "bike": bike_svg,
    "bus": bus_svg,
    "truck": truck_svg
}

vehicle_counts = {
    "car": int(car_count),
    "bike": int(bike_count),
    "bus": int(bus_count),
    "truck": int(truck_count)
}

vehicle_display_limit = 40

vehicles = []

for vehicle_type, count in vehicle_counts.items():
    display_count = min(count, vehicle_display_limit)

    for index in range(display_count):
        vehicles.append(vehicle_type)

random.seed(42)
random.shuffle(vehicles)

lane_vehicles = [[] for _ in range(4)]

for index, vehicle_type in enumerate(vehicles):
    lane_index = index % 4
    lane_vehicles[lane_index].append(vehicle_type)

lane_html = []

for lane_index, lane in enumerate(lane_vehicles):
    lane_vehicle_html = ""

    for vehicle_index, vehicle_type in enumerate(lane):
        start_position = (vehicle_index * 19 + lane_index * 7) % 95
        duration = random.randint(9, 17)
        delay = random.randint(0, duration)

        lane_vehicle_html += f"""
        <div class="vehicle {vehicle_type}"
             style="
                left:{start_position}%;
                animation-duration:{duration}s;
                animation-delay:-{delay}s;
             ">
            {vehicle_svgs[vehicle_type]}
        </div>
        """

    lane_html.append(f"""
    <div class="road-lane">
        <div class="lane-name">Lane {lane_index + 1}</div>
        {lane_vehicle_html}
    </div>
    """)

road_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">

<style>
* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    padding: 0;
    background: #252c34;
    font-family: Arial, sans-serif;
    color: #ffffff;
}}

.road {{
    background: #252c34;
    border: 1px solid #45515e;
    border-radius: 12px;
    padding: 14px;
    overflow: hidden;
}}

.road-label {{
    color: #80bdff;
    font-size: 18px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 6px;
}}

.road-subtitle {{
    color: #d0dbe5;
    font-size: 13px;
    text-align: center;
    margin-bottom: 12px;
}}

.road-stage {{
    position: relative;
    overflow: hidden;
    background: #30373f;
    border-top: 4px solid #c4cbd2;
    border-bottom: 4px solid #c4cbd2;
}}

.road-lane {{
    height: 86px;
    position: relative;
    overflow: hidden;
    border-bottom: 2px dashed #8e9aa6;
    background: #30373f;
}}

.road-lane:last-child {{
    border-bottom: none;
}}

.lane-name {{
    position: absolute;
    left: 7px;
    top: 5px;
    z-index: 4;
    color: #ffffff;
    font-size: 12px;
    font-weight: 800;
    background: rgba(20,27,35,.8);
    padding: 3px 6px;
    border-radius: 4px;
}}

.vehicle {{
    position: absolute;
    top: 30px;
    height: 42px;
    animation-name: moveForward;
    animation-timing-function: linear;
    animation-iteration-count: infinite;
    will-change: transform;
}}

.vehicle svg {{
    display: block;
    height: 42px;
    overflow: visible;
    filter: drop-shadow(0 2px 2px rgba(0,0,0,.4));
}}

.vehicle.car svg {{
    width: 66px;
}}

.vehicle.bus svg {{
    width: 112px;
}}

.vehicle.truck svg {{
    width: 108px;
}}

.vehicle.bike {{
    top: 36px;
    height: 32px;
}}

.vehicle.bike svg {{
    width: 46px;
    height: 32px;
}}

.virtual-sensor {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 3px;
    background: repeating-linear-gradient(
        to bottom,
        #4ba5ff 0px,
        #4ba5ff 9px,
        transparent 9px,
        transparent 16px
    );
    z-index: 5;
    pointer-events: none;
}}

.sensor-label {{
    position: absolute;
    top: 7px;
    left: 50%;
    transform: translateX(-50%);
    color: #75bdff;
    font-size: 13px;
    font-weight: 800;
    white-space: nowrap;
    background: rgba(20,27,35,.9);
    padding: 4px 8px;
    border-radius: 5px;
    z-index: 6;
}}

@keyframes moveForward {{
    from {{
        transform: translateX(-150px);
    }}
    to {{
        transform: translateX(110vw);
    }}
}}

.road-foot {{
    color: #c1cfdd;
    font-size: 12px;
    line-height: 1.5;
    padding-top: 10px;
}}
</style>
</head>

<body>
<div class="road">

    <div class="road-label">
        Virtual sensor · count {vehicle_total}
    </div>

    <div class="road-subtitle">
        All vehicles move forward · Multiple lanes
    </div>

    <div class="road-stage">
        <div class="sensor-label">Virtual sensor</div>
        <div class="virtual-sensor"></div>

        {"".join(lane_html)}
    </div>

    <div class="road-foot">
        Virtual traffic simulation. Displayed vehicles are samples of the
        entered counts. Up to {vehicle_display_limit} vehicles of each
        type are displayed.
    </div>

</div>
</body>
</html>
"""

st.markdown(
    '<div class="panel"><div class="panel-title">Live road simulation</div><div class="small-note">Virtual sensor · Forward-moving vehicles · Multiple lanes</div></div>',
    unsafe_allow_html=True
)

components.html(
    road_html,
    height=470,
    scrolling=False
)

left, right = st.columns([2, 1])

with left:
    st.markdown(
        '<div class="panel"><div class="panel-title">Traffic class probabilities</div></div>',
        unsafe_allow_html=True
    )

    prob_df = pd.DataFrame({
        "Traffic class": [str(c).title() for c in classes],
        "Probability": [probability_map[c] for c in classes]
    })

    fig_prob = px.bar(
        prob_df,
        x="Traffic class",
        y="Probability",
        color="Traffic class",
        color_discrete_map={
            str(c).title(): get_class_color(c)
            for c in classes
        },
        text=prob_df["Probability"].map(lambda x: f"{x:.1%}")
    )

    fig_prob.update_layout(
        template="plotly_dark",
        paper_bgcolor="#151f2b",
        plot_bgcolor="#151f2b",
        margin=dict(l=10, r=10, t=10, b=10),
        height=300,
        showlegend=False,
        yaxis=dict(tickformat=".0%", range=[0, 1.15])
    )

    fig_prob.update_traces(textposition="outside")

    st.plotly_chart(fig_prob, use_container_width=True)

with right:
    st.markdown(
        '<div class="panel"><div class="panel-title">Predicted congestion</div></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="metric"><div class="metric-value" style="color:{get_class_color(prediction)};font-size:2rem">{str(prediction).title()}</div><div class="metric-label">Confidence: {confidence:.1%}</div><div class="metric-sub">Prediction from the trained classification model.</div></div>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="panel"><div class="panel-title">Vehicle Count Summary</div></div>',
        unsafe_allow_html=True
    )

    summary = pd.DataFrame({
        "Vehicle type": ["Cars", "Motorcycles", "Buses", "Trucks"],
        "Count": [car_count, bike_count, bus_count, truck_count]
    })

    fig_summary = px.bar(
        summary,
        x="Vehicle type",
        y="Count",
        color="Vehicle type",
        color_discrete_map={
            "Cars": "#4b9fe8",
            "Motorcycles": "#8b7cf6",
            "Buses": "#e7bd4b",
            "Trucks": "#ef6d9b"
        }
    )

    fig_summary.update_layout(
        template="plotly_dark",
        paper_bgcolor="#151f2b",
        plot_bgcolor="#151f2b",
        margin=dict(l=5, r=5, t=5, b=5),
        height=300,
        showlegend=False
    )

    st.plotly_chart(fig_summary, use_container_width=True)

st.markdown(
    '<div class="panel"><div class="panel-title">Model Evaluation</div><div class="small-note">Evaluation using a held-out test split.</div></div>',
    unsafe_allow_html=True
)

eval_df = data.copy()

eval_df["Hour"] = pd.to_datetime(
    eval_df["Time"],
    format="%I:%M:%S %p",
    errors="coerce"
).dt.hour

eval_df["Date"] = pd.to_numeric(
    eval_df["Date"],
    errors="coerce"
)

feature_cols = [
    "CarCount",
    "BikeCount",
    "BusCount",
    "TruckCount",
    "Date",
    "Hour",
    "Day of the week"
]

eval_df = eval_df.dropna(
    subset=feature_cols + ["Traffic Situation"]
)

X_eval = eval_df[feature_cols]
y_eval = eval_df["Traffic Situation"]

_, X_test, _, y_test = train_test_split(
    X_eval,
    y_eval,
    test_size=0.20,
    random_state=42,
    stratify=y_eval
)

y_test_pred = model.predict(X_test)

eval_accuracy = accuracy_score(
    y_test,
    y_test_pred
)

report = classification_report(
    y_test,
    y_test_pred,
    output_dict=True,
    zero_division=0
)

weighted_f1 = report.get(
    "weighted avg",
    {}
).get("f1-score", 0)

met1, met2, met3 = st.columns(3)

met1.metric("Test Accuracy", f"{eval_accuracy:.1%}")
met2.metric("Weighted F1-score", f"{weighted_f1:.1%}")
met3.metric("Test Records", f"{len(y_test):,}")

chart1, chart2 = st.columns(2)

with chart1:
    st.markdown(
        '<div class="panel"><div class="panel-title">Traffic Situation Distribution</div></div>',
        unsafe_allow_html=True
    )

    dist = (
        data["Traffic Situation"]
        .astype(str)
        .str.title()
        .value_counts()
        .rename_axis("Traffic situation")
        .reset_index(name="Records")
    )

    fig_dist = px.bar(
        dist,
        x="Traffic situation",
        y="Records",
        color="Traffic situation",
        color_discrete_map={
            str(c).title(): get_class_color(c)
            for c in classes
        }
    )

    fig_dist.update_layout(
        template="plotly_dark",
        paper_bgcolor="#151f2b",
        plot_bgcolor="#151f2b",
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False
    )

    st.plotly_chart(fig_dist, use_container_width=True)

with chart2:
    st.markdown(
        '<div class="panel"><div class="panel-title">Confusion Matrix</div></div>',
        unsafe_allow_html=True
    )

    cm = confusion_matrix(
        y_test,
        y_test_pred,
        labels=classes
    )

    fig_cm = px.imshow(
        cm,
        x=[str(c).title() for c in classes],
        y=[str(c).title() for c in classes],
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Records"
        }
    )

    fig_cm.update_layout(
        template="plotly_dark",
        paper_bgcolor="#151f2b",
        plot_bgcolor="#151f2b",
        height=320,
        margin=dict(l=10, r=10, t=10, b=10)
    )

    st.plotly_chart(fig_cm, use_container_width=True)

st.markdown(
    '<div class="panel"><div class="panel-title">Recorded Observations</div><div class="small-note">Observations recorded during this app session.</div></div>',
    unsafe_allow_html=True
)

if st.session_state.observations:
    observations_df = pd.DataFrame(
        st.session_state.observations
    )

    st.dataframe(
        observations_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = observations_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download observations CSV",
        csv_data,
        "Traffic_Session_Observations.csv",
        "text/csv"
    )

else:
    st.info(
        "No observations recorded yet. Enter traffic counts and click Record & Classify Now."
    )