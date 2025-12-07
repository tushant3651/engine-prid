import streamlit as st
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.base import clone

import plotly.graph_objects as go

st.set_page_config(page_title="Engine Predictor", layout="wide")

# ---------------- CSV Loader ----------------
def load_csv(file):

    for enc in ["utf-8", "latin1", "ISO-8859-1", "windows-1252"]:
        try:
            file.seek(0)
            df = pd.read_csv(file, encoding=enc)
            break
        except:
            continue

    st.write(f"✅ Loaded {len(df)} rows initially")
    
    df.columns = df.columns.str.strip()

    # Remove row with units
    if len(df) > 0 and df.iloc[0].astype(str).str.contains("unit|ppm|°c|ratio|mg|kw", case=False).any():
        df = df.drop(index=0)
        st.write(f"ℹ️ Removed header row with units. Rows remaining: {len(df)}")

    df.reset_index(drop=True, inplace=True)

    # Drop completely empty columns (like DATE, TIME, Unnamed columns)
    df = df.dropna(axis=1, how='all')
    
    # Drop columns that are mostly empty (>95% NaN)
    threshold = len(df) * 0.95
    df = df.dropna(axis=1, thresh=len(df) - threshold)
    
    # Drop columns with 'Unnamed' in the name
    df = df.loc[:, ~df.columns.str.contains('Unnamed', case=False)]
    
    st.write(f"📋 Columns after cleanup: {list(df.columns)}")
    
    # Clean number text
    for c in df.columns:
        df[c] = (
            df[c]
            .astype(str)
            .replace({"ppm": "", "°C": "", "°c": "", ",": ""}, regex=True)
        )
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Show diagnostic info before dropping
    initial_count = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # Count NaN values per column
    nan_counts = df.isna().sum()
    if nan_counts.sum() > 0:
        st.warning(f"⚠️ Found NaN values in columns: {nan_counts[nan_counts > 0].to_dict()}")
    
    df = df.dropna(how="any").reset_index(drop=True)
    
    st.write(f"📊 After cleaning: {len(df)} rows (dropped {initial_count - len(df)} rows with NaN/Inf)")
    
    if len(df) == 0:
        st.error("❌ No valid data remains after cleaning! Check your CSV file format and values.")
        st.info("💡 Tips: Ensure all numeric columns contain valid numbers, no text except in headers.")
        return None
    
    return df


# ---------------- Model Class ----------------
class EnginePredictor:

    def __init__(self):
        self.inputs = ["SPEED", "TORQUE", "FIQ", "Air Fuel Raito", "Boost pr"]
        self.outputs = ["EXH Temp", "THC", "NOX", "BSFC"]

        self.labels = {
            "SPEED": "Engine Speed (RPM)",
            "TORQUE": "Torque (Nm)",
            "FIQ": "Fuel Injection Quantity (mg/cycle)",
            "Air Fuel Raito": "Air Fuel Ratio",
            "Boost pr": "Boost Pressure (bar)",
            "EXH Temp": "Exhaust Temp (°C)",
            "THC": "THC (ppm)",
            "NOX": "NOx (ppm)",
            "BSFC": "BSFC (g/kWh)",
        }

        self.model_store = {}
        self.metrics = {}
        self.best_model = {}
        self.trained = False

    def available_models(self):
        return {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=0.5),
            "Lasso Regression": Lasso(alpha=0.01, max_iter=10000),
            "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
            "SVR (RBF Kernel)": SVR(kernel="rbf"),
        }

    def validate_columns(self, df):
        missing = [c for c in self.inputs + self.outputs if c not in df.columns]
        if missing:
            st.error("Missing required columns: " + ", ".join(missing))
            available = list(df.columns)
            st.info(f"Available columns: {', '.join(available)}")
            return False
        return True

    def train(self, df, test_size):

        if not self.validate_columns(df):
            return False

        data = df[self.inputs + self.outputs].dropna().reset_index(drop=True)
        
        if len(data) == 0:
            st.error("❌ No valid data rows after extracting required columns!")
            return False
        
        if len(data) < 5:
            st.error(f"❌ Not enough data! Need at least 5 rows, found {len(data)}")
            return False

        X = data[self.inputs].values
        
        # Adjust test_size if dataset is too small
        min_test_samples = max(1, int(len(data) * 0.1))
        if len(data) * test_size < min_test_samples:
            test_size = min_test_samples / len(data)
            st.warning(f"⚠️ Adjusted test size to {test_size:.1%} due to small dataset")
        
        train_idx, test_idx = train_test_split(range(len(data)), test_size=test_size, random_state=42)

        X_train, X_test = X[train_idx], X[test_idx]
        self.train_df, self.test_df = data.iloc[train_idx], data.iloc[test_idx]
        
        st.info(f"📊 Training on {len(train_idx)} samples, testing on {len(test_idx)} samples")

        self.model_store, self.metrics, self.best_model = {}, {}, {}

        for out in self.outputs:
            y = data[out].values
            y_train, y_test = y[train_idx], y[test_idx]

            self.model_store[out] = {}
            self.metrics[out] = {}

            for name, base_model in self.available_models().items():
                try:
                    scaler = StandardScaler()
                    Xtr = scaler.fit_transform(X_train)
                    Xts = scaler.transform(X_test)

                    model = clone(base_model)
                    model.fit(Xtr, y_train)
                    pred = model.predict(Xts)

                    self.model_store[out][name] = (model, scaler)
                    self.metrics[out][name] = {
                        "r2": r2_score(y_test, pred),
                        "rmse": np.sqrt(mean_squared_error(y_test, pred)),
                        "mae": mean_absolute_error(y_test, pred),
                        "y_test": y_test,
                        "y_pred": pred,
                    }

                except Exception as e:
                    st.warning(f"⚠️ Failed to train {name} for {out}: {str(e)}")
                    continue

            if not self.metrics[out]:
                st.error(f"❌ No models successfully trained for {out}")
                return False

            # pick best model
            best = max(self.metrics[out], key=lambda m: self.metrics[out][m]["r2"])
            self.best_model[out] = best

        self.trained = True
        return True

    def predict(self, values):
        result = {}
        for out in self.outputs:
            model, scaler = self.model_store[out][self.best_model[out]]
            pred = model.predict(scaler.transform(np.array(values).reshape(1, -1)))[0]
            result[out] = pred
        return result

    def get_equation(self, out):
        model_name = self.best_model[out]
        model, _ = self.model_store[out][model_name]

        if not hasattr(model, "coef_"):  
            return f"⚠ {model_name} cannot produce a mathematical equation (non-linear)."

        terms = [f"{coef:.4f}×{inp}" for coef, inp in zip(model.coef_, self.inputs)]
        return f"{out} = " + " + ".join(terms) + f" + {model.intercept_:.4f}"


# ---------------- Plot ----------------
def plot(metrics, label, model_name):
    m = metrics[model_name]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=m["y_test"], y=m["y_pred"], mode="markers", name="Predictions"))
    fig.add_trace(go.Scatter(x=[min(m["y_test"]), max(m["y_test"])],
                             y=[min(m["y_test"]), max(m["y_test"])],
                             mode="lines", name="Perfect Fit"))
    fig.update_layout(
        height=260, 
        title=f"{label} ({model_name})",
        xaxis_title="Actual",
        yaxis_title="Predicted"
    )
    return fig


# ---------------- UI ----------------
def main():

    st.title("🚗 Engine Performance & Emission Predictor")

    if "predictor" not in st.session_state:
        st.session_state.predictor = EnginePredictor()

    predictor: EnginePredictor = st.session_state.predictor

    file = st.file_uploader("📁 Upload CSV File", type=["csv"])
    if not file:
        st.info("Upload your test dataset to continue.")
        return

    df = load_csv(file)
    
    if df is None or len(df) == 0:
        return

    # Train
    test_size = st.sidebar.slider("Test Split (%)", 10, 40, 20) / 100
    if st.sidebar.button("Train Model"):
        with st.spinner("Training models..."):
            success = predictor.train(df, test_size)
        if success:
            st.success("✅ Model training completed!")
        else:
            st.error("❌ Model training failed. Check the errors above.")

    if not predictor.trained:
        return

    # Prediction UI
    st.sidebar.subheader("Input Parameters")
    input_mode = st.sidebar.radio("Input Mode", ["Sliders", "Manual Entry"], horizontal=True)
    
    input_vals = []
    for col in predictor.inputs:
        mn, mx, md = df[col].min(), df[col].max(), df[col].median()
        
        if input_mode == "Sliders":
            val = st.sidebar.slider(predictor.labels[col], float(mn), float(mx), float(md))
        else:
            val = st.sidebar.number_input(predictor.labels[col], float(mn), float(mx), float(md), format="%.2f")
        
        input_vals.append(val)

    if st.sidebar.button("Predict"):
        st.session_state.prediction = predictor.predict(input_vals)
        st.session_state.input_vals = input_vals

    # Results
    if "prediction" in st.session_state:

        preds = st.session_state.prediction
        st.header("📌 Prediction Results")
        cols = st.columns(4)

        for i, out in enumerate(predictor.outputs):
            val = preds[out]
            cols[i % 4].metric(predictor.labels[out], f"{val:.2f}")

        # Best Model Table
        st.subheader("🏆 Best Model Performance")
        table = pd.DataFrame({
            "Output": [predictor.labels[o] for o in predictor.outputs],
            "Best Model": [predictor.best_model[o] for o in predictor.outputs],
            "R² Score": [f"{predictor.metrics[o][predictor.best_model[o]]['r2']:.4f}" for o in predictor.outputs],
            "RMSE": [f"{predictor.metrics[o][predictor.best_model[o]]['rmse']:.4f}" for o in predictor.outputs],
            "MAE": [f"{predictor.metrics[o][predictor.best_model[o]]['mae']:.4f}" for o in predictor.outputs],
        })

        st.table(table)

        # 2 Graphs Per Row
        st.subheader("📈 Model Fit Visualization")
        graph_cols = st.columns(2)

        for i, out in enumerate(predictor.outputs):
            model_name = predictor.best_model[out]
            fig = plot(predictor.metrics[out], predictor.labels[out], model_name)
            graph_cols[i % 2].plotly_chart(fig, use_container_width=True)

        # Equations
        st.subheader("🧮 Model Equations (Linear Models Only)")
        for out in predictor.outputs:
            st.write(f"**{predictor.labels[out]}**")
            st.code(predictor.get_equation(out))


main()