import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from scipy.stats import entropy

st.title("🧠 RNG Intelligence Engine — Level 4 (Hedge Fund Mode)")

# =========================
# LOAD DATA
# =========================
file = st.file_uploader("Upload CSV (Round_ID, Timestamp, Outcome)")

if file:
    df = pd.read_csv(file)
else:
    st.info("Using simulated data")
    df = pd.DataFrame({
        "Outcome": np.random.choice(["P1", "P2", "TIE"], 800, p=[0.46,0.46,0.08])
    })

# =========================
# ENCODING
# =========================
le = LabelEncoder()
df["enc"] = le.fit_transform(df["Outcome"])
labels = le.classes_

# =========================
# STATISTICS
# =========================
st.header("📊 Market Statistics")

counts = df["Outcome"].value_counts()
st.write(counts)

probs = counts / len(df)

# entropy (randomness measure)
ent = entropy(probs, base=2)
max_ent = np.log2(3)

st.metric("Entropy", f"{ent:.4f}")
st.metric("Randomness Efficiency", f"{ent/max_ent*100:.2f}%")

# =========================
# MARKOV CHAIN
# =========================
st.header("🔁 Transition Matrix (Markov Model)")

states = ["P1", "P2", "TIE"]
matrix = pd.DataFrame(0, index=states, columns=states)

for i in range(len(df)-1):
    a = df.iloc[i]["Outcome"]
    b = df.iloc[i+1]["Outcome"]
    matrix.loc[a, b] += 1

matrix = matrix.div(matrix.sum(axis=1), axis=0).fillna(0)

st.dataframe(matrix)

# =========================
# STREAK ANALYSIS
# =========================
st.header("🔥 Streak Behavior")

streaks = []
c = 1

for i in range(1, len(df)):
    if df["Outcome"].iloc[i] == df["Outcome"].iloc[i-1]:
        c += 1
    else:
        streaks.append(c)
        c = 1
streaks.append(c)

st.metric("Max Streak", max(streaks))
st.metric("Avg Streak", np.mean(streaks))

# anomaly detection (simple statistical deviation)
mean_streak = np.mean(streaks)
anomalies = [s for s in streaks if s > mean_streak * 2]

st.metric("Anomaly Streaks", len(anomalies))

# =========================
# FEATURE ENGINEERING
# =========================
window = 4
X, y = [], []

arr = df["enc"].values

for i in range(window, len(arr)):
    X.append(arr[i-window:i])
    y.append(arr[i])

X = np.array(X)
y = np.array(y)

# =========================
# ML MODEL (ENSEMBLE CORE)
# =========================
st.header("🤖 AI Prediction Engine")

if len(X) > 20:

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    model = RandomForestClassifier(n_estimators=200, max_depth=8)
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    st.metric("Model Accuracy", f"{acc*100:.2f}%")

    latest = X[-1].reshape(1, -1)
    proba = model.predict_proba(latest)[0]

    prediction = labels[np.argmax(proba)]
    confidence = np.max(proba)

    st.subheader("Prediction Output")

    for i, label in enumerate(labels):
        st.write(f"{label}: {proba[i]*100:.2f}%")

    st.success(f"Predicted: {prediction}")
    st.metric("Confidence", f"{confidence*100:.2f}%")

    # =========================
    # MONTE CARLO SIMULATION
    # =========================
    st.header("🎲 Monte Carlo Simulation")

    runs = 2000
    results = np.random.choice(labels, size=runs, p=proba)

    mc = Counter(results)
    st.write(mc)

    # =========================
    # PNL ENGINE (TRADING STYLE)
    # =========================
    st.header("💰 PnL Engine (Simulation Trading)")

    stake = st.number_input("Stake per trade", value=10)

    actual = st.selectbox("Actual Outcome", labels)

    if st.button("Run Trade"):

        if prediction == actual:
            pnl = stake * 0.9
        else:
            pnl = -stake

        st.metric("PnL Result", pnl)

# =========================
# SYSTEM STATUS
# =========================
st.header("🟢 System Status")

st.success("Statistical Engine: ACTIVE")
st.success("Markov Engine: ACTIVE")
st.success("AI Engine: ACTIVE")
st.success("Monte Carlo: ACTIVE")
st.success("PnL System: ACTIVE")
