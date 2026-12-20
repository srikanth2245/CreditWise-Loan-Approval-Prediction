import pandas as pd
import streamlit as st
from model import train, FEATURES

st.set_page_config(page_title="CreditWise", page_icon="📊")
st.title("CreditWise")
st.write("Explore how a classifier predicts historical loan approval labels.")
st.caption("Educational demo only. Use fictional values. Do not use for lending decisions.")
model, defaults, metrics = st.cache_resource(train)()
with st.form("scenario"):
    cols = st.columns(2)
    row = {}
    for i, key in enumerate(FEATURES):
        label = key.replace("_", " ").replace("DTI Ratio", "Debt-to-income ratio (0.34 = 34%)")
        row[key] = cols[i % 2].number_input(label, min_value=0.0,
                    value=float(defaults[key]), step=0.01 if key == 'DTI_Ratio' else 1.0)
    submitted = st.form_submit_button("Run prediction", type="primary")
if submitted:
    score = model.predict_proba(pd.DataFrame([row]))[0, 1]
    st.subheader("Predicted label · " + ("Yes" if score > 0.5 else "No"))
    st.metric("Model score for Yes", f"{score:.1%}")
    st.caption("This score is not a verified probability of loan approval.")
st.divider()
st.subheader("Test results")
for col, (name, value) in zip(st.columns(4), metrics.items()):
    col.metric(name, f"{value:.1%}")
st.caption("190 held-out records · Yes is the positive class · Majority baseline 68.4%")
