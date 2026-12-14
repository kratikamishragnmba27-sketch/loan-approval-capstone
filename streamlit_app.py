import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import numpy as np

st.set_page_config(page_title="Loan Approval Decision Support", page_icon="🏦", layout="wide")
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT.parent / "models" / "loan_approval_model.joblib"
st.title("🏦 Loan Approval Decision-Support App")
st.caption("Academic prototype | Human-in-the-loop credit assessment | Synthetic training data")
@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)
bundle = load_bundle()
model = bundle["pipeline"]

with st.sidebar:
    st.header("Applicant information")
    dependents = st.number_input("Number of dependents",0,10,1)
    education = st.selectbox("Education",[" Graduate"," Not Graduate"])
    self_emp = st.selectbox("Self-employed",[" No"," Yes"])
    income = st.number_input("Annual income (₹)",min_value=100000, max_value=100000000, value=6000000, step=100000)
    loan = st.number_input("Requested loan amount (₹)",min_value=100000, max_value=100000000, value=15000000, step=100000)
    term = st.selectbox("Loan term (years)",[2,4,6,8,10,12,14,16,18,20],index=4)
    cibil = st.slider("CIBIL score",300,900,700)
    st.subheader("Asset details")
    residential = st.number_input("Residential assets (₹)",0,200000000,8000000,step=100000)
    commercial = st.number_input("Commercial assets (₹)",0,200000000,2000000,step=100000)
    luxury = st.number_input("Luxury assets (₹)",0,200000000,5000000,step=100000)
    bank = st.number_input("Bank assets (₹)",0,200000000,3000000,step=100000)
    threshold = st.slider("Approval probability threshold",0.30,0.80,0.50,0.05)

if st.button("Assess application", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "no_of_dependents":dependents,"education":education,"self_employed":self_emp,
        "income_annum":income,"loan_amount":loan,"loan_term":term,"cibil_score":cibil,
        "residential_assets_value":residential,"commercial_assets_value":commercial,
        "luxury_assets_value":luxury,"bank_asset_value":bank
    }])
    p = float(model.predict_proba(row)[0,1])
    label = "APPROVAL CANDIDATE" if p >= threshold else "MANUAL REVIEW / NOT RECOMMENDED"
    c1,c2,c3 = st.columns(3)
    c1.metric("Estimated approval probability",f"{p:.1%}")
    c2.metric("Decision-support category",label)
    c3.metric("Loan-to-income ratio",f"{loan/max(income,1):.2f}x")
    st.progress(min(max(p,0),1))
    st.warning("This is a model-generated screening signal, not a credit sanction or rejection. A qualified credit officer must verify documents, policy rules, affordability, fraud checks and applicant circumstances.")
    # Transparent reason codes based on simple directional checks; not a SHAP substitute.
    reasons=[]
    if cibil < 650: reasons.append("Credit score is below the prototype's 650 reference point; verify bureau history and recent repayment conduct.")
    else: reasons.append("Credit score is above the prototype's 650 reference point.")
    ratio=loan/max(income,1)
    if ratio > 3: reasons.append("Requested loan is more than 3 times annual income; reassess repayment capacity and loan sizing.")
    else: reasons.append("Requested loan is within 3 times annual income; still calculate EMI-to-income using verified obligations.")
    assets=residential+commercial+luxury+bank
    if assets < loan: reasons.append("Declared assets are below requested principal; verify asset ownership, valuation and encumbrances.")
    else: reasons.append("Declared assets exceed requested principal; collateral value and enforceability still require verification.")
    if term > 15: reasons.append("Longer tenure increases exposure duration; test rate and income stress scenarios.")
    st.subheader("Reason codes for officer review")
    for x in reasons: st.write("• "+x)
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
            sv = sv[-1]
        vals = np.asarray(sv)
        if vals.ndim == 3:
            vals = vals[0, :, -1]
        elif vals.ndim == 2:
            vals = vals[0]
        feature_names = prep.get_feature_names_out()
        shap_table = pd.DataFrame({"feature":feature_names, "shap_value":vals})
        shap_table["absolute_impact"] = shap_table["shap_value"].abs()
        shap_table = shap_table.sort_values("absolute_impact", ascending=False).head(8)
        st.caption("Positive SHAP values push the model toward Approved; negative values push it toward Rejected. These are model contributions, not causal explanations.")
        st.dataframe(shap_table[["feature","shap_value"]], use_container_width=True, hide_index=True)
    except Exception as e:
        st.info("SHAP explanation could not be rendered in this environment. Use the saved XGBoost model and SHAP TreeExplainer after installing the requirements. Technical detail: " + str(e)[:180])
    st.subheader("Required human checks")
    st.write("- Verify KYC, income evidence, bureau report, existing debt and source of funds.")
    st.write("- Apply the lender's approved credit policy and affordability methodology.")
    st.write("- Check adverse-action / decline reasons, fair-treatment requirements and data quality.")
    st.write("- Record officer override with reason and retain an audit trail.")
st.divider()
st.caption("Model: "+str(bundle.get("model_name","Tree ensemble"))+" | Threshold is configurable for demonstration. No automated lending decision is made.")
