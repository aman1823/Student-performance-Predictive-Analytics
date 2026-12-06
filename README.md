# Student Performance Prediction — Applied Predictive Analytics

## 1. Project overview
This end-to-end Applied Predictive Analytics project estimates a student's final exam score from study habits, attendance, previous academic performance, assignment completion, sleep, internet access, extracurricular activity, and self-reported stress.

It demonstrates the predictive analytics workflow:
1. Define a real-world prediction problem.
2. Prepare and inspect data.
3. Preprocess numerical and categorical features.
4. Train multiple regression models.
5. Compare models using MAE, RMSE, R², and cross-validation.
6. Save the best model.
7. Use the model through a Streamlit web application.

## 2. Important dataset note
`data/student_performance.csv` is a reproducible **synthetic demonstration dataset** generated for this project. It is not real student records and should not be used to make real academic decisions. For a research submission, replace it with an approved real dataset (with consent and privacy safeguards), then retrain the model.

## 3. Folder structure
```text
student_performance_predictive_analytics/
├── data/
│   └── student_performance.csv
├── models/
│   └── best_model.joblib       # created after training
├── outputs/
│   ├── model_comparison.csv    # created after training
│   ├── evaluation_summary.json # created after training
│   ├── actual_vs_predicted.png # created after training
│   └── residual_distribution.png # created after training
├── app.py
├── src_train_model.py
├── requirements.txt
└── README.md
```

## 4. Run locally
Use Python 3.10 or newer.

```bash
# Create and activate a virtual environment (recommended)
python -m venv .venv

# Windows
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train and evaluate models
python src_train_model.py

# Launch the prediction dashboard
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

## 5. Models and evaluation
Two regression algorithms are compared:
- Random Forest Regressor
- Gradient Boosting Regressor

Metrics:
- **MAE:** average absolute prediction error, in score points.
- **RMSE:** penalizes larger prediction errors more heavily.
- **R²:** proportion of target variance explained by the model.
- **5-fold CV MAE:** checks performance stability across training folds.

The model with the lowest holdout-test MAE is saved as `models/best_model.joblib`. Always inspect the test metrics and residual plot; do not report assumed or fabricated accuracy.

## 6. Suggested analysis questions for your report
- Which model produces the lowest test MAE?
- How close are the predictions to actual scores?
- Are errors larger for very high or very low scores?
- How might attendance and previous scores relate to final performance?
- What limitations arise from synthetic data and simplified assumptions?
- What privacy, fairness, and consent safeguards would be needed before real deployment?

## 7. Future enhancements
- Use a verified public or institution-approved dataset.
- Add feature importance and SHAP explanations.
- Track model performance across student groups for fairness.
- Add confidence intervals or prediction ranges.
- Store only consented, minimal, anonymized student information.
- Deploy the dashboard with access controls.

## 8. Responsible use
This project is an academic prototype. A prediction must never be used alone to deny opportunities, penalize students, or label their potential. Any real deployment needs validated data, human review, privacy protection, and bias testing.
