# employee-attrition-analysis
# Employee Attrition Analysis & Prediction

## Overview

This project analyzes employee attrition using the IBM HR Analytics Employee Attrition dataset. The objective is to identify factors that contribute to employee turnover and build machine learning models capable of predicting whether an employee is likely to leave the company.

The project combines Exploratory Data Analysis (EDA), data visualization, feature analysis, and machine learning techniques to generate actionable business insights.

---

## Technologies Used

* Python
* Pandas
* Matplotlib
* Scikit-Learn
* Machine Learning
* Exploratory Data Analysis (EDA)

---

## Project Structure

```text
employee-attrition-analysis/
│
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── images/
│   ├── attrition_distribution.png
│   ├── overtime_attrition.png
│   ├── age_attrition.png
│   ├── income_attrition.png
│   ├── job_satisfaction_attrition.png
│   ├── department_attrition.png
│   ├── job_role_attrition.png
│   ├── years_at_company_attrition.png
│   ├── distance_from_home_attrition.png
│   ├── correlation_matrix.png
│   └── feature_importance.png
│
├── results/
│   ├── insights.txt
│   └── model_metrics.txt
│
├── src/
│   ├── analysis.py
│   └── train_model.py
│
├── requirements.txt
└── README.md
```

---

## Project Goals

* Analyze employee attrition patterns
* Identify key factors influencing employee turnover
* Visualize workforce trends
* Train machine learning models
* Compare model performance
* Generate business recommendations

---

## Exploratory Data Analysis

The analysis explored:

* Employee Attrition Distribution
* Overtime Impact
* Age Distribution
* Monthly Income Analysis
* Job Satisfaction Analysis
* Department Attrition
* Job Role Attrition
* Years at Company Analysis
* Distance from Home Analysis
* Feature Correlation Analysis

---

## Key Findings

### Overtime Matters

Employees working overtime were significantly more likely to leave the company.

### Compensation Matters

Monthly income was identified as one of the strongest predictors of employee attrition.

### Employee Experience Matters

Years at company and total working years strongly influenced turnover risk.

### Distance Matters

Longer commuting distances contributed to attrition risk.

### Job Satisfaction Matters

Employees with lower satisfaction levels showed increased attrition rates.

---

## Machine Learning Models

### Logistic Regression

Performance:

* Accuracy: 87.76%
* Precision: 55%
* Recall: 44%
* F1 Score: 49%

### Random Forest

Performance:

* Accuracy: 87.07%
* Precision: 53%
* Recall: 26%
* F1 Score: 34%

### Best Model

Although both models achieved similar accuracy, Logistic Regression achieved significantly better recall and F1 score for attrition prediction.

Therefore, Logistic Regression was selected as the preferred model for this business problem.

---

## Feature Importance

The most influential features identified by the machine learning model were:

1. MonthlyIncome
2. OverTime
3. Age
4. YearsAtCompany
5. DailyRate
6. MonthlyRate
7. TotalWorkingYears
8. StockOptionLevel
9. HourlyRate
10. DistanceFromHome

These features provide valuable insights into factors affecting employee retention.

---

## Visualizations

### Employee Attrition Distribution

![Attrition Distribution](images/attrition_distribution.png)

### Attrition by Overtime

![Overtime Attrition](images/overtime_attrition.png)

### Job Satisfaction vs Attrition

![Job Satisfaction](images/job_satisfaction_attrition.png)

### Correlation Matrix

![Correlation Matrix](images/correlation_matrix.png)

### Feature Importance

![Feature Importance](images/feature_importance.png)

---

## Business Recommendations

* Monitor employee overtime and workload.
* Review compensation strategies.
* Strengthen onboarding and retention programs.
* Improve employee engagement and satisfaction.
* Consider flexible work arrangements for employees with long commutes.

---

## Dataset

IBM HR Analytics Employee Attrition Dataset.

The dataset contains employee demographic, compensation, job satisfaction, performance, and attrition information used for workforce analytics and predictive modeling.

---

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run exploratory analysis:

```bash
cd src
python analysis.py
```

Run machine learning models:

```bash
cd src
python train_model.py
```

---

## Future Improvements

* Hyperparameter tuning
* Cross-validation
* XGBoost implementation
* Employee attrition dashboard
* Model deployment using Flask/FastAPI
* Real-time prediction API

---

## Author

Oussama Ksantini

Software Engineer | Machine Learning Enthusiast | AI Learner
