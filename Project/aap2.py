import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import numpy as np
import pandas as pd

# --------------------------
# REQUIRED FOR .EXE SUPPORT
# --------------------------
import matplotlib
matplotlib.use("Agg")       # <-- IMPORTANT FOR PYINSTALLER

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.base import clone
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

class EnginePredictor:
    def _init_(self):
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
        self.df = None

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
            return False, "Missing required columns: " + ", ".join(missing)
        return True, "OK"

    def train(self, df, test_size, callback=None):
        valid, msg = self.validate_columns(df)
        if not valid:
            return False, msg

        data = df[self.inputs + self.outputs].dropna().reset_index(drop=True)
        
        if len(data) == 0:
            return False, "No valid data rows after extracting required columns!"
        
        if len(data) < 5:
            return False, f"Not enough data! Need at least 5 rows, found {len(data)}"

        X = data[self.inputs].values
        
        min_test_samples = max(1, int(len(data) * 0.1))
        if len(data) * test_size < min_test_samples:
            test_size = min_test_samples / len(data)
        
        train_idx, test_idx = train_test_split(range(len(data)), test_size=test_size, random_state=42)

        X_train, X_test = X[train_idx], X[test_idx]
        self.train_df, self.test_df = data.iloc[train_idx], data.iloc[test_idx]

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
                    
                    if callback:
                        callback(f"Trained {name} for {out}")

                except Exception as e:
                    if callback:
                        callback(f"Failed to train {name} for {out}: {str(e)}")
                    continue

            if not self.metrics[out]:
                return False, f"No models successfully trained for {out}"

            best = max(self.metrics[out], key=lambda m: self.metrics[out][m]["r2"])
            self.best_model[out] = best

        self.trained = True
        self.df = df
        return True, f"Training completed! Trained on {len(train_idx)} samples, tested on {len(test_idx)} samples"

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


class EngineGUI:
    def _init_(self, root):
        self.root = root
        self.root.title("🚗 Engine Performance & Emission Predictor")
        self.root.geometry("1200x800")
        
        self.predictor = EnginePredictor()
        self.input_vars = {}
        
        self.setup_ui()
        
    def setup_ui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.tab1 = ttk.Frame(self.notebook)
        self.notebook.add(self.tab1, text="📁 Data & Training")
        
        self.tab2 = ttk.Frame(self.notebook)
        self.notebook.add(self.tab2, text="🔮 Prediction")
        
        self.tab3 = ttk.Frame(self.notebook)
        self.notebook.add(self.tab3, text="📊 Results & Graphs")
        
        self.tab4 = ttk.Frame(self.notebook)
        self.notebook.add(self.tab4, text="🧮 Equations")
        
        self.setup_tab1()
        self.setup_tab2()
        self.setup_tab3()
        self.setup_tab4()

    def setup_tab1(self):
        title = tk.Label(self.tab1, text="Engine Performance & Emission Predictor", 
                        font=("Arial", 16, "bold"), fg="#2c3e50")
        title.pack(pady=10)
        
        frame_upload = ttk.LabelFrame(self.tab1, text="Upload CSV File", padding=10)
        frame_upload.pack(fill='x', padx=20, pady=10)
        
        self.file_label = tk.Label(frame_upload, text="No file selected", fg="gray")
        self.file_label.pack(side='left', padx=10)
        
        btn_browse = ttk.Button(frame_upload, text="Browse CSV", command=self.load_csv)
        btn_browse.pack(side='right', padx=10)
        
        frame_train = ttk.LabelFrame(self.tab1, text="Training Configuration", padding=10)
        frame_train.pack(fill='x', padx=20, pady=10)
        
        tk.Label(frame_train, text="Test Split (%):").grid(row=0, column=0, padx=5, pady=5)
        self.test_split_var = tk.IntVar(value=20)
        test_slider = tk.Scale(frame_train, from_=10, to=40, orient='horizontal', 
                              variable=self.test_split_var, length=300)
        test_slider.grid(row=0, column=1, padx=5, pady=5)
        
        btn_train = ttk.Button(frame_train, text="Train Model", command=self.train_model)
        btn_train.grid(row=1, column=0, columnspan=2, pady=10)
        
        frame_log = ttk.LabelFrame(self.tab1, text="Training Log", padding=10)
        frame_log.pack(fill='both', expand=True, padx=20, pady=10)
        
        self.log_text = scrolledtext.ScrolledText(frame_log, height=15, state='disabled')
        self.log_text.pack(fill='both', expand=True)

    def setup_tab2(self):
        frame_inputs = ttk.LabelFrame(self.tab2, text="Input Parameters", padding=20)
        frame_inputs.pack(fill='both', expand=True, padx=20, pady=20)
        
        row = 0
        for col in self.predictor.inputs:
            label = self.predictor.labels[col]
            tk.Label(frame_inputs, text=label + ":", font=("Arial", 10)).grid(
                row=row, column=0, sticky='w', padx=10, pady=10)
            
            var = tk.DoubleVar(value=0)
            entry = tk.Entry(frame_inputs, textvariable=var, width=20, font=("Arial", 10))
            entry.grid(row=row, column=1, padx=10, pady=10)
            
            self.input_vars[col] = var
            row += 1
        
        btn_predict = ttk.Button(frame_inputs, text="🔮 Predict", command=self.make_prediction)
        btn_predict.grid(row=row, column=0, columnspan=2, pady=20)

    def setup_tab3(self):
        canvas = tk.Canvas(self.tab3)
        scrollbar = ttk.Scrollbar(self.tab3, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self.results_frame = ttk.LabelFrame(self.scrollable_frame, text="📌 Prediction Results", padding=20)
        self.results_frame.pack(fill='x', padx=20, pady=10)
        
        self.performance_frame = ttk.LabelFrame(self.scrollable_frame, text="🏆 Best Model Performance", padding=20)
        self.performance_frame.pack(fill='x', padx=20, pady=10)
        
        self.graphs_frame = ttk.LabelFrame(self.scrollable_frame, text="📈 Model Fit Visualization", padding=20)
        self.graphs_frame.pack(fill='both', expand=True, padx=20, pady=10)

    def setup_tab4(self):
        frame_eq = ttk.LabelFrame(self.tab4, text="🧮 Model Equations (Linear Models Only)", padding=20)
        frame_eq.pack(fill='both', expand=True, padx=20, pady=20)
        
        self.eq_text = scrolledtext.ScrolledText(frame_eq, height=20, font=("Courier", 10))
        self.eq_text.pack(fill='both', expand=True)

    def log(self, message):
        self.log_text.config(state='normal')
        self.log_text.insert('end', message + '\n')
        self.log_text.see('end')
        self.log_text.config(state='disabled')
        self.root.update()

    def load_csv(self):
        filename = filedialog.askopenfilename(
            title="Select CSV File",
            filetypes=[("CSV files", ".csv"), ("All files", ".*")]
        )
        
        if not filename:
            return
            
        try:
            df = None
            for enc in ["utf-8", "latin1", "ISO-8859-1", "windows-1252"]:
                try:
                    df = pd.read_csv(filename, encoding=enc)
                    break
                except:
                    continue
            
            if df is None:
                messagebox.showerror("Error", "Could not read CSV file")
                return
            
            self.log(f"✅ Loaded {len(df)} rows initially")
            
            df.columns = df.columns.str.strip()
            
            if len(df) > 0 and df.iloc[0].astype(str).str.contains("unit|ppm|°c|ratio|mg|kw", case=False).any():
                df = df.drop(index=0)
                self.log(f"ℹ Removed header row with units. Rows remaining: {len(df)}")
            
            df.reset_index(drop=True, inplace=True)
            df = df.dropna(axis=1, how='all')
            threshold = len(df) * 0.95
            df = df.dropna(axis=1, thresh=len(df) - threshold)
            df = df.loc[:, ~df.columns.str.contains('Unnamed', case=False)]
            
            self.log(f"📋 Columns after cleanup: {list(df.columns)}")
            
            for c in df.columns:
                df[c] = df[c].astype(str).replace({"ppm": "", "°C": "", "°c": "", ",": ""}, regex=True)
                df[c] = pd.to_numeric(df[c], errors="coerce")
            
            initial_count = len(df)
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.dropna(how="any").reset_index(drop=True)
            
            self.log(f"📊 After cleaning: {len(df)} rows (dropped {initial_count - len(df)} rows with NaN/Inf)")
            
            if len(df) == 0:
                messagebox.showerror("Error", "No valid data remains after cleaning!")
                return
            
            self.predictor.df = df
            self.file_label.config(text=filename.split('/')[-1], fg="green")
            
            for col in self.predictor.inputs:
                if col in df.columns:
                    mn, mx, md = df[col].min(), df[col].max(), df[col].median()
                    self.input_vars[col].set(float(md))
            
            messagebox.showinfo("Success", f"CSV loaded successfully!\n{len(df)} rows available for training")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV:\n{str(e)}")

    def train_model(self):
        if self.predictor.df is None:
            messagebox.showwarning("Warning", "Please load a CSV file first!")
            return
        
        self.log("\n" + "="*50)
        self.log("Starting model training...")
        self.log("="*50)
        
        test_size = self.test_split_var.get() / 100
        
        success, msg = self.predictor.train(self.predictor.df, test_size, callback=self.log)
        
        if success:
            self.log("\n" + msg)
            self.log("✅ Model training completed!")
            messagebox.showinfo("Success", "Model training completed successfully!")
        else:
            self.log(f"\n❌ Training failed: {msg}")
            messagebox.showerror("Error", f"Training failed:\n{msg}")

    def make_prediction(self):
        if not self.predictor.trained:
            messagebox.showwarning("Warning", "Please train the model first!")
            return
        
        try:
            input_vals = [self.input_vars[col].get() for col in self.predictor.inputs]
            predictions = self.predictor.predict(input_vals)
            self.display_results(predictions)
            self.notebook.select(2)
            
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{str(e)}")

    def display_results(self, predictions):
        for widget in self.results_frame.winfo_children():
            widget.destroy()
        
        row = 0
        for i, out in enumerate(self.predictor.outputs):
            label = self.predictor.labels[out]
            value = predictions[out]
            
            tk.Label(self.results_frame, text=label + ":", font=("Arial", 12, "bold")).grid(
                row=row, column=0, sticky='w', padx=20, pady=10)
            tk.Label(self.results_frame, text=f"{value:.2f}", font=("Arial", 12), fg="#2980b9").grid(
                row=row, column=1, sticky='w', padx=20, pady=10)
            row += 1
        
        self.display_performance()
        self.display_graphs()
        self.display_equations()

    def display_performance(self):
        for widget in self.performance_frame.winfo_children():
            widget.destroy()
        
        columns = ("Output", "Best Model", "R² Score", "RMSE", "MAE")
        tree = ttk.Treeview(self.performance_frame, columns=columns, show='headings', height=5)
        
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=150)
        
        for out in self.predictor.outputs:
            label = self.predictor.labels[out]
            best_model = self.predictor.best_model[out]
            metrics = self.predictor.metrics[out][best_model]
            
            tree.insert('', 'end', values=(
                label,
                best_model,
                f"{metrics['r2']:.4f}",
                f"{metrics['rmse']:.4f}",
                f"{metrics['mae']:.4f}"
            ))
        
        tree.pack(fill='both', expand=True)

    def display_graphs(self):
        for widget in self.graphs_frame.winfo_children():
            widget.destroy()
        
        fig = Figure(figsize=(12, 8))
        
        for i, out in enumerate(self.predictor.outputs):
            ax = fig.add_subplot(2, 2, i+1)
            
            model_name = self.predictor.best_model[out]
            metrics = self.predictor.metrics[out][model_name]
            
            y_test = metrics['y_test']
            y_pred = metrics['y_pred']
            
            ax.scatter(y_test, y_pred, alpha=0.6, label='Predictions')
            ax.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 
                   'r--', label='Perfect Fit')
            
            ax.set_xlabel('Actual')
            ax.set_ylabel('Predicted')
            ax.set_title(f"{self.predictor.labels[out]}\n({model_name})")
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.graphs_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)

    def display_equations(self):
        self.eq_text.delete(1.0, 'end')
        
        for out in self.predictor.outputs:
            label = self.predictor.labels[out]
            equation = self.predictor.get_equation(out)
            
            self.eq_text.insert('end', f"\n{label}\n")
            self.eq_text.insert('end', "="*60 + "\n")
            self.eq_text.insert('end', f"{equation}\n\n")


def main():
    root = tk.Tk()
    app = EngineGUI(root)
    root.mainloop()


if _name_ == "_main_":
    main()
