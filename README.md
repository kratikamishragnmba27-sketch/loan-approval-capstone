# Loan Approval Decision-Support App (Capstone Project 12)
**IILM University, Greater Noida | MBA Business Analytics Specialisation (2025–2027)**  
**Team:** Kratika Mishra (0067) | Saumya Chaturvedi (2528) | Ashish Gupta (0201) | Chhaya Bhuiyan (5625) | Ishika Bhadauria (0221)  
**Faculty Guide:** Dr. Samrat Mukherjee

## Overview
An explainable, human-in-the-loop loan approval decision-support prototype built using **XGBoost**, **SHAP TreeExplainer**, **cost-based thresholding**, and **Streamlit**.

## Repository Structure
```text
├── app/
│   └── streamlit_app.py              # Interactive Streamlit UI with SHAP & policy prompts
├── models/
│   └── loan_approval_model.joblib    # Saved preprocessing + XGBoost pipeline
├── data/
│   └── loan_approval_dataset_simulated.csv
├── train_model.py                    # Model training script
└── requirements.txt                  # Python dependencies for Streamlit Cloud
```

## Quick Start (Local & Streamlit Cloud)
1. Install dependencies: `pip install -r requirements.txt`
2. Run locally: `streamlit run app/streamlit_app.py`
3. Deploy on **Streamlit Community Cloud**: Point main file path to `app/streamlit_app.py`.
