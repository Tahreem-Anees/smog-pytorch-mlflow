"""Web app: smog prediction for tomorrow. Run: streamlit run app.py"""
import json                   # read results

import pandas as pd           # tables
import streamlit as st        # web app
import torch                  # PyTorch

from config import CSV_FILE, MODEL_FILE, CLASSES  # settings
from data import make_features                    # same features as training
from model import SmogNet                         # same network

st.set_page_config(page_title="SmogNet Pakistan", page_icon="🌫️", layout="wide")  # browser tab

# Calm colours: navy, teal, purple, grey
st.markdown("""
<style>
.hero {background: linear-gradient(120deg, #14213D, #1F4E5F 55%, #4C3F6B);
       padding: 30px 34px; border-radius: 16px; color: #F4F5F7; margin-bottom: 18px;}
.hero h1 {color: #FFFFFF; margin: 0; padding: 0; font-size: 2rem;}
[data-testid="stMetric"] {background: #FFFFFF; border-left: 5px solid #0F766E;
       border-radius: 12px; padding: 14px;}
.card {padding: 24px; border-radius: 14px; color: #FFFFFF; font-size: 1.4rem; font-weight: 700;}
</style>
<div class="hero"><h1>SmogNet Pakistan</h1>
Will tomorrow be a smog day? A PyTorch neural network answers for 4 cities.</div>
""", unsafe_allow_html=True)


@st.cache_resource                      # load only one time
def load_model():
    saved = torch.load(MODEL_FILE, weights_only=True)      # safe loading
    model = SmogNet(saved["hidden"], saved["dropout"])     # same shape
    model.load_state_dict(saved["state"])                  # put the weights in
    model.eval()                                           # dropout OFF
    return model


data = pd.read_csv(CSV_FILE)                               # clean data
with open("reports/results.json") as file:                 # training results
    info = json.load(file)

predict_tab, result_tab, tune_tab = st.tabs(["Predict", "Model results", "Tuning runs"])

with predict_tab:
    left, right = st.columns([1, 2], gap="large")          # two columns
    city = left.selectbox("City", sorted(data["city"].unique()), index=3)  # Lahore first
    rows = data[data["city"] == city]                      # rows of this city
    date = left.selectbox("Day in the data", rows["date"].iloc[::-1])      # newest first
    row = rows[rows["date"] == date].copy()                # chosen day
    for column, label in [("pm2_5", "PM2.5 today"), ("pm2_5_7day", "PM2.5 7-day average"),
                          ("no2", "NO2 today"), ("wind_speed", "Wind speed")]:
        value = float(row[column].iloc[0])                 # real value
        row[column] = left.number_input(label, 0.0, 3000.0, value, key=f"{column}-{city}-{date}")

    with torch.no_grad():                                  # no gradients
        chance = float(torch.softmax(load_model()(make_features(row)), dim=1)[0, 1])
    smog = chance >= 0.5                                   # same rule as argmax
    colour = "#4C3F6B" if smog else "#0F766E"              # purple = smog, teal = clean
    right.markdown(f'<div class="card" style="background:{colour}">Next day: {CLASSES[int(smog)]}</div>',
                   unsafe_allow_html=True)
    right.metric("Chance of smog", f"{chance * 100:.1f}%")
    right.progress(chance)                                 # bar from 0 to 100
    right.caption("Last 30 days of PM2.5 up to the chosen day")
    right.line_chart(rows[rows["date"] <= date].tail(30), x="date", y="pm2_5", color="#0F766E")

with result_tab:
    test, base = info["test"], info["baseline"]            # scores
    cols = st.columns(4)                                   # 4 boxes
    for box, key in zip(cols, ["accuracy", "precision", "recall", "f1"]):
        box.metric("Test " + key, f"{test[key]:.3f}")
    st.info(f"Simple guess 'tomorrow = today': accuracy {base['accuracy']:.3f}, F1 {base['f1']:.3f}")
    st.subheader("Confusion matrix (test set)")
    st.table(pd.DataFrame([[test["tn"], test["fp"]], [test["fn"], test["tp"]]],
                          index=["Real: No smog", "Real: Smog"],
                          columns=["Said: No smog", "Said: Smog"]))
    st.subheader("Loss curves")
    st.line_chart(pd.read_csv("reports/history.csv"), x="epoch",
                  y=["train_loss", "val_loss"], color=["#0F766E", "#5B4B8A"])
    st.caption(f"Best epoch: {info['best_epoch']}. We keep the weights of this epoch.")

with tune_tab:
    st.write(f"Optuna made {info['runs']} runs. Best values:")
    st.table(pd.Series(info["params"], name="value").astype(str))
    st.dataframe(pd.read_csv("reports/trials.csv"), hide_index=True)