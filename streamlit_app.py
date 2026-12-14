import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

st.set_page_config(
    page_title="Loan Approval Decision Support",
    page_icon="🏦",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "loan_approval_model.joblib"

st.title("🏦 Loan Approval Decision-Support App")
st.caption("Academic prototype | Human-in-the-loop credit assessment | Cost-optimised threshold & SHAP explainability")

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

bundle = load_bundle()
model = bundle["pipeline"]

# Sidebar Applicant Inputs
st.sidebar.header("Applicant information")
dependents = st.sidebar.number_input("Number of dependents", min_value=0, max_value=10, value=2, step=1)
education = st.sidebar.selectbox("Education", [" Graduate", " Not Graduate"])
self_emp = st.sidebar.selectbox("Self-employed", [" No", " Yes"])
income = st.sidebar.number_input("Annual income (₹)", min_value=100000, max_value=100000000, value=2490000, step=50000)
loan = st.sidebar.number_input("Requested loan amount (₹)", min_value=100000, max_value=200000000, value=5670000, step=100000)
term = st.sidebar.selectbox("Loan term (years)", [2, 4, 6, 8, 10, 12, 14, 16, 18, 20], index=6)
cibil = st.sidebar.slider("CIBIL score", min_value=300, max_value=900, value=731, step=1)

st.sidebar.subheader("Asset details")
residential = st.sidebar.number_input("Residential assets (₹)", min_value=0, max_value=200000000, value=6160000, step=100000)
commercial = st.sidebar.number_input("Commercial assets (₹)", min_value=0, max_value=200000000, value=740000, step=100000)
luxury = st.sidebar.number_input("Luxury assets (₹)", min_value=0, max_value=200000000, value=1240000, step=100000)
bank = st.sidebar.number_input("Bank assets (₹)", min_value=0, max_value=200000000, value=1000000, step=100000)

# Cost-optimised default threshold = 0.60 (Sweet-spot for 2:1 / 3:1 FP vs FN cost ratio)
threshold = st.sidebar.slider(
    "Approval probability threshold",
    min_value=0.35,
    max_value=0.80,
    value=0.60,
    step=0.05,
    help="0.50 = Baseline demo | 0.60 = Balanced cost-optimised sweet-spot | 0.75 = Prudent NPA control"
)

if st.sidebar.button("Assess application", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "no_of_dependents": dependents,
        "education": education,
        "self_employed": self_emp,
        "income_annum": income,
        "loan_amount": loan,
        "loan_term": term,
        "cibil_score": cibil,
        "residential_assets_value": residential,
        "commercial_assets_value": commercial,
        "luxury_assets_value": luxury,
        "bank_asset_value": bank,
    }])

    p = float(model.predict_proba(row)[0, 1])
    label = "APPROVAL CANDIDATE" if p >= threshold else "MANUAL REVIEW / NOT RECOMMENDED"
    ratio = loan / max(income, 1)
    assets = residential + commercial + luxury + bank

    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated approval probability", f"{p:.1%}")
    c2.metric("Decision-support category", label)
    c3.metric("Loan-to-income ratio", f"{ratio:.2f}x")

    st.progress(min(max(p, 0.0), 1.0))
    st.warning(
        "This is a model-generated screening signal, not a credit sanction or rejection. "
        "A qualified credit officer must verify documents, policy rules, affordability, fraud checks and applicant circumstances."
    )

    # Policy-based Officer Review Prompts
    reasons = []
    if cibil < 650:
        reasons.append("Credit score is below the prototype's 650 reference point; verify bureau history and recent repayment conduct.")
    else:
        reasons.append("Credit score is above the prototype's 650 reference point.")

    if ratio > 3.0:
        reasons.append("Requested loan is more than 3 times annual income; reassess repayment capacity and loan sizing.")
    else:
        reasons.append("Requested loan is within 3 times annual income; still calculate EMI-to-income using verified obligations.")

    if assets < loan:
        reasons.append("Declared assets are below requested principal; verify asset ownership, valuation and encumbrances.")
    else:
        reasons.append("Declared assets exceed requested principal; collateral value and enforceability still require verification.")

    if term >= 14:
        reasons.append("Longer tenure increases exposure duration; test rate and income stress scenarios.")

    st.subheader("Reason codes for officer review")
    for r in reasons:
        st.write(f"• {r}")

    # Local SHAP Attribution
    st.subheader("Model explanation (SHAP)")
    try:
        import shap
        prep = model.named_steps["preprocess"]
        clf = model.named_steps["classifier"]
        transformed = prep.transform(row)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(transformed)
        if isinstance(sv, list):
            vals = np.asarray(sv[1])[0]
        else:
            vals = np.asarray(sv)[0]
            if vals.ndim > 1:
                vals = vals[:, 1]

        feature_names = [f.replace("num__", "").replace("cat__", "") for f in prep.get_feature_names_out()]
        shap_table = pd.DataFrame({
            "feature": feature_names,
            "shap_value": vals,
            "absolute_impact": np.abs(vals)
        }).sort_values("absolute_impact", ascending=False).head(8)

        st.caption("Positive SHAP values push the model toward Approved; negative values push it toward Rejected. These are model contributions, not causal explanations.")
        st.dataframe(shap_table[["feature", "shap_value"]], use_container_width=True, hide_index=True)
    except Exception as e:
        st.info(
            "SHAP explanation could not be rendered in this environment. "
            f"Use the saved XGBoost model and SHAP TreeExplainer after installing the requirements. Technical detail: {e}"
        )

    st.subheader("Required human checks")
    st.write("- Verify KYC, income evidence, bureau report, existing debt and source of funds.")
    st.write("- Apply the lender's approved credit policy and affordability methodology.")
    st.write("- Check adverse-action / decline reasons, fair-treatment requirements and data quality.")
    st.write("- Record officer override with reason and retain an audit trail.")

st.divider()
st.caption(
    f"Model: {bundle.get('model_name', 'Tree ensemble')} | "
    f"Active Threshold: {threshold:.2f} (Cost-optimised default: 0.60). No automated lending decision is made."
)
