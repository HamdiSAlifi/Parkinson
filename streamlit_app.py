"""Demo UI: streamlit run streamlit_app.py (API harus jalan)."""
import os

import requests
import streamlit as st

from src.data_prep import feature_names, load_data

API_URL = os.getenv("API_URL", "http://localhost:8000")
df = load_data()
st.title("Parkinson UPDRS Demo")
st.caption("Demo akademik, bukan alat diagnosis.")
values = {f: st.number_input(f, value=float(df[f].median()), format="%.6f") for f in feature_names(df)}
values["sex"] = int(values["sex"])
if st.button("Prediksi"):
    response = requests.post(f"{API_URL}/predict", json=values, timeout=10)
    if response.ok:
        st.json(response.json())
    else:
        st.error(response.text)
