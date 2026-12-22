"""Streamlit entry point; full pages are added after the modelling pipeline."""
import streamlit as st

st.set_page_config(page_title="Credit Risk & Loan Default Prediction System", page_icon="📊", layout="wide")
st.title("Credit Risk & Loan Default Prediction System")
st.info("The application interface will be connected to validated model artifacts after the training and evaluation phases.")
st.caption("Educational portfolio project — not for real-world lending decisions.")
