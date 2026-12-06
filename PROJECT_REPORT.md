# Project Report: Student Performance Prediction Using Applied Predictive Analytics

## Abstract
This project applies predictive analytics to estimate student final examination scores from academic, behavioral, and lifestyle indicators. A regression workflow is implemented using Python and scikit-learn. Random Forest and Gradient Boosting models are trained and compared using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R-squared. A Streamlit interface demonstrates how a trained model can support exploratory what-if analysis. The included data is synthetic and is intended only for demonstrating the workflow.

## 1. Problem statement
Students and educators may benefit from early signals that indicate when additional academic support could be useful. The objective is to estimate a continuous final exam score from information available before the final examination.

## 2. Objectives
- Explore factors associated with academic outcomes.
- Build and compare supervised regression models.
- Evaluate generalization on a held-out test set.
- Create a simple interactive prediction application.
- Discuss limitations, privacy, and responsible use.

## 3. Dataset description
The demonstration dataset contains 1,200 synthetic student records. Input features include daily study hours, attendance percentage, previous exam score, completed assignments, sleep hours, internet access, extracurricular activity, and stress level. The target is final exam score (0–100). Since the data is synthetic, any measured performance reflects the data-generation process and must not be interpreted as evidence of real-world predictive accuracy.

## 4. Methodology
1. Load the CSV dataset and separate predictors from the target.
2. Split data into training (80%) and test (20%) sets.
3. Impute missing numeric values with the median and scale numeric features.
4. Impute categorical values with the most frequent category and one-hot encode them.
5. Train Random Forest and Gradient Boosting regressors.
6. Compare test MAE, RMSE, R², and five-fold cross-validation MAE.
7. Save the best model and generate diagnostic plots.

## 5. Evaluation
Run `python src_train_model.py`. The script writes actual measured metrics to `outputs/model_comparison.csv` and `outputs/evaluation_summary.json`. Insert those values into the final submission after running the experiment. Do not claim a performance result before execution.

## 6. Application
The Streamlit dashboard accepts student feature values and displays an estimated final score with a broad performance band. It is a demonstration of model use, not an automated student assessment system.

## 7. Limitations
- The dataset is synthetic and does not represent a real institution.
- Relationships in generated data are simplified.
- Self-reported variables such as stress and sleep may be noisy.
- Performance can differ substantially across schools, courses, and cohorts.
- Predictions do not establish causation.

## 8. Ethical considerations
Real student data requires informed consent, data minimization, secure storage, and appropriate access control. The model should be checked for systematic errors across relevant groups. Predictions should support human-led assistance, not high-stakes decisions.

## 9. Conclusion
The project demonstrates a complete applied predictive analytics pipeline, from data preparation and model comparison to deployment in an interactive application. A meaningful real-world conclusion requires retraining and validation on a suitable, authorized dataset.
