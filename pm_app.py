from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "results" / "models"
THRESHOLD_FILE = ROOT / "results" / "tables" / "cost_sensitive_threshold.csv"


def engineer_features(df):
    out = pd.DataFrame(index=df.index)
    out["air_temp"] = df["Air temperature [K]"]
    out["process_temp"] = df["Process temperature [K]"]
    out["rotational_speed"] = df["Rotational speed [rpm]"]
    out["torque"] = df["Torque [Nm]"]
    out["tool_wear"] = df["Tool wear [min]"]

    out["temp_diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    out["power_w"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * (2 * np.pi / 60)
    out["wear_torque"] = df["Tool wear [min]"] * df["Torque [Nm]"]

    type_dummies = pd.get_dummies(df["Type"], prefix="type")
    out = pd.concat([out, type_dummies], axis=1)
    return out


def load_threshold():
    if THRESHOLD_FILE.exists():
        t_df = pd.read_csv(THRESHOLD_FILE)
        row = t_df[t_df["label"] != "default"]
        if not row.empty:
            return float(row.iloc[0]["threshold"])
    return 0.12


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "best_model.joblib")
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    explainer = shap.TreeExplainer(model)
    return model, scaler, explainer


st.set_page_config(page_title="Predictive Maintenance Demo", page_icon="🔧")
model, scaler, explainer = load_artifacts()
cost_threshold = load_threshold()

st.title("Predictive Maintenance — Failure Risk Demo")
st.caption("Enter machine sensor readings to see failure probability and SHAP explanation.")

col1, col2 = st.columns(2)
with col1:
    machine_type = st.selectbox("Product quality variant", ["L", "M", "H"], index=0)
    air_temp = st.slider("Air temperature (K)", 295.0, 305.0, 300.0, 0.1)
    process_temp = st.slider("Process temperature (K)", 305.0, 314.0, 310.0, 0.1)
with col2:
    rotational_speed = st.slider("Rotational speed (rpm)", 1150, 2900, 1500, 10)
    torque = st.slider("Torque (Nm)", 3.0, 77.0, 40.0, 0.5)
    tool_wear = st.slider("Tool wear (min)", 0, 260, 100, 1)

raw = pd.DataFrame([{
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear,
    "Type": machine_type,
}])

X = engineer_features(raw)
for col in ["type_L", "type_M", "type_H"]:
    if col not in X.columns:
        X[col] = False
X = X[scaler.feature_names_in_]

X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns)
proba = model.predict_proba(X_scaled)[0, 1]

st.subheader(f"Predicted failure probability: {proba:.1%}")

c1, c2 = st.columns(2)
with c1:
    flag_default = proba >= 0.50
    st.metric("Default threshold (0.50)", "FLAG" if flag_default else "OK")
with c2:
    flag_optimal = proba >= cost_threshold
    st.metric(f"Cost-optimal threshold ({cost_threshold:.2f})", "FLAG" if flag_optimal else "OK")

if flag_optimal and not flag_default:
    st.info("The default 0.50 threshold would miss this one, but the cost-optimal threshold flags it.")

st.subheader("Why the model predicted this")
shap_values = explainer(X_scaled)
if shap_values.values.ndim == 3:
    shap_values = shap_values[..., 1]

contrib = pd.Series(shap_values.values[0], index=X.columns).sort_values(key=abs, ascending=True)
st.bar_chart(contrib)
