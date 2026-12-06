"""
Train and evaluate predictive models for student final exam scores.
Run: python src_train_model.py
"""
import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data", "student_performance.csv")
MODEL_DIR = os.path.join(ROOT, "models")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["final_exam_score"])
y = df["final_exam_score"]

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

candidates = {
    "Random Forest": RandomForestRegressor(
        n_estimators=250, max_depth=12, min_samples_leaf=2, random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=180, learning_rate=0.05, max_depth=2, random_state=42
    )
}

results = []
best_name, best_pipeline, best_mae = None, None, float("inf")

for name, estimator in candidates.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    r2 = r2_score(y_test, pred)
    cv_mae = -cross_val_score(
        pipe, X_train, y_train, cv=5,
        scoring="neg_mean_absolute_error"
    ).mean()
    results.append({
        "model": name, "MAE": round(mae, 3),
        "RMSE": round(rmse, 3), "R2": round(r2, 3),
        "5_fold_CV_MAE": round(cv_mae, 3)
    })
    if mae < best_mae:
        best_name, best_pipeline, best_mae = name, pipe, mae

metrics = pd.DataFrame(results).sort_values("MAE")
metrics.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)
joblib.dump(best_pipeline, os.path.join(MODEL_DIR, "best_model.joblib"))

# Actual vs predicted plot
pred = best_pipeline.predict(X_test)
plt.figure(figsize=(7, 5))
sns.scatterplot(x=y_test, y=pred, alpha=0.65)
plt.plot([0, 100], [0, 100], linestyle="--")
plt.xlabel("Actual exam score")
plt.ylabel("Predicted exam score")
plt.title(f"Actual vs Predicted — {best_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "actual_vs_predicted.png"), dpi=160)
plt.close()

# Residual distribution
residuals = y_test - pred
plt.figure(figsize=(7, 5))
sns.histplot(residuals, kde=True)
plt.xlabel("Prediction error (actual - predicted)")
plt.title("Residual Distribution")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "residual_distribution.png"), dpi=160)
plt.close()

summary = {
    "selected_model": best_name,
    "test_MAE": round(mean_absolute_error(y_test, pred), 3),
    "test_RMSE": round(mean_squared_error(y_test, pred) ** 0.5, 3),
    "test_R2": round(r2_score(y_test, pred), 3),
    "training_rows": len(X_train),
    "testing_rows": len(X_test)
}
with open(os.path.join(OUT_DIR, "evaluation_summary.json"), "w") as f:
    json.dump(summary, f, indent=4)

print("Training completed.")
print(metrics.to_string(index=False))
print("\nBest model:", best_name)
print("Saved model to models/best_model.joblib")
