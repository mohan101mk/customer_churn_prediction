# 📊 Telecom Customer Churn Analytics Dashboard

An end-to-end machine learning and data analytics application designed to predict real-time customer churn risk. This project features a robust **Random Forest Classification** model trained on the classic IBM Telco dataset and served via an interactive, production-ready **Streamlit** dashboard.

## 🔗 Live Application
👉 [Click here to view the Live Interactive Dashboard](https://customerchurnprediction-dxhwnsp9vg8v2sajsdgg4e.streamlit.app/)

---

## 🚀 Project Overview & Architecture

Customer retention is one of the primary growth levers in subscription-based business models. This project bridges data science and software engineering by embedding a predictive model directly into a user-facing analytical tool. 

The application architecture bypasses heavy full-stack boilerplate by utilizing Streamlit's unified native runtime to load pre-trained pipeline artifacts directly into memory, delivering sub-millisecond local inference.

```text
[IBM Telco Dataset] ──> [Google Colab: Cleaning, Preprocessing & Training]
                                  │
                                  ▼ (Serialized via Joblib)
                    [churn_rf_model.joblib] & [churn_scaler.joblib]
                                  │
                                  ▼
                    [Streamlit App Runtime (app.py)] ──> [Interactive UI Dashboard]
```



## Tech Stack & Core Libraries

- Language: Python
- Machine Learning Engine: Scikit-Learn
- Data Processing: Pandas, NumPy
- Model Serialization: Joblib
- Web Framework & UI: Streamlit

---

## Machine Learning Pipeline

### 1. Data Cleaning & Feature Engineering

#### Type Casting
Identified and resolved a critical data type issue in the TotalCharges feature, where blank string values (" ") masked missing data. These values were converted to numeric format using coercion, and incomplete records were removed to ensure data consistency.

#### Categorical Encoding
Applied binary mapping to boolean features and performed multi-class One-Hot Encoding (drop_first=True) on nominal variables such as:

- Contract Type
- Internet Service
- Payment Method

This approach reduces multicollinearity while preserving categorical information.

#### Feature Scaling
Applied StandardScaler to continuous numerical features:

- Tenure
- MonthlyCharges
- TotalCharges

Scaling ensures uniform feature magnitudes and improves model stability during evaluation and future experimentation.

---

### 2. Model Selection & Class Imbalance Handling

The dataset exhibits class imbalance, with approximately:

- 26% churned customers
- 74% retained customers

Since failing to identify a churning customer can have significant business costs, the model prioritizes Recall and F1-Score over raw accuracy.

#### Selected Algorithm
Random Forest Classifier

#### Configuration

python RandomForestClassifier(     n_estimators=100,     max_depth=10,     class_weight='balanced',     random_state=42 ) 

The class_weight='balanced' parameter automatically adjusts class weights inversely proportional to class frequencies, increasing the penalty for misclassifying churned customers and improving minority-class detection.

---

## How to Run Locally

### Prerequisites

- Python 3.8 or higher

### Installation Steps

#### 1. Clone the Repository

bash git clone https://github.com/yourusername/customer-churn-prediction.git cd customer-churn-prediction 

#### 2. Install Dependencies

bash pip install -r requirements.txt 

#### 3. Launch the Streamlit Application

bash streamlit run app.py 

#### 4. Open in Browser

Navigate to:

text http://localhost:8501 

---

## Key Dashboard Insights

The interactive Streamlit dashboard enables users to simulate customer profiles through input controls and receive real-time churn predictions.

### Features Delivered

#### Granular Churn Probability
Displays a churn probability score, helping identify high-risk customers and distinguish them from stable accounts.

#### Contextual Business Insights
Generates business-oriented retention recommendations based on customer attributes, including:

- Month-to-month contract risk
- Early-stage customers with tenure below six months
- High-value customers showing churn tendencies
- Contract and service-related risk indicators

These insights help stakeholders identify retention opportunities and take proactive measures to reduce customer attrition.
