# 🏬 AI-Powered Retail Analytics & Smart Inventory Planner

An end-to-end predictive business intelligence application that combines **Time-Series Machine Learning Forecasting** with **Inventory Optimization Analytics** to solve a critical supply chain problem: balancing product stock levels against future market demand.

Built dynamically using **Streamlit**, **Plotly**, and **Scikit-Learn**, this system acts as a real-world tool for retail managers to prevent revenue leakage from stockouts and reduce overhead costs from overstocking.

---

## 🌟 Key Features

*   **📊 Multi-Tab Diagnostic Dashboard (BI):** Visualizes deep business metrics, tracks revenue growth curves, and analyzes weekly/monthly seasonality using interactive Plotly elements.
*   **🔮 Time-Series Forecasting Engine (AI/ML):** Implements a **Random Forest Regressor** trained on historical trends. It dynamically leverages advanced feature engineering like **temporal lag characteristics** to forecast demand for the upcoming 7 days.
*   **📦 Automated Supply Chain Decision Panel:** Translates ML predictions into operational decisions by calculating recommended safety stocks, alerting stakeholders of potential stockout vulnerabilities in real time.

---

## 🛠️ Tech Stack & Architecture

*   **Dashboard Framework:** Streamlit (Python-based interactive UI)
*   **Data Manipulation:** Pandas, NumPy
*   **Data Visualization:** Plotly Express & Plotly Graph Objects (High-performance vector charts)
*   **Machine Learning Pipeline:** Scikit-Learn (Random Forest Regressor, Evaluation metrics like $R^2$ Score and MAE)

---

## 🔬 Core Analytics & ML Methodology

This project highlights critical Data Analyst and Data Science workflows:
1.  **Feature Engineering:** Converting raw timestamped logs into granular features (`Day_Of_Week`, `Month`, `Day_Of_Month`).
2.  **Lag Architecture:** Creating rolling data shifts (`Lag_1_Day`, `Lag_7_Days`) to feed historical autocorrelation properties directly into the machine learning algorithm.
3.  **Operations Logic:** Implementing industrial supply chain guardrails, such as a **20% dynamic safety buffer** on top of the mathematical prediction values.

---

## 🚀 How to Set Up and Run Locally

Follow these sequential steps to boot up the production application on your local machine:

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<YOUR_GITHUB_USERNAME>/AI-Retail-Inventory-Planner.git
cd AI-Retail-Inventory-Planner