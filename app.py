import streamlit as st
import pandas as pd

st.set_page_config(page_title="Retail Sales Dashboard", layout="wide")
st.title("Retail Sales Analysis Dashboard")
st.write("MLOps Project - DVC + MLflow + Streamlit")

df = pd.read_csv("data/retail_sales.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head(10))

st.subheader("1. Total Amount by Product Category")
st.image("total_amount_barchart.png", width=700)

st.subheader("2. Male vs Female Purchase by Category")
st.image("gender_amount_barchart.png", width=700)

# Summary Table
st.subheader("Summary: Total Amount by Category and Gender")
grouped = df.groupby(["Product Category", "Gender"])["Total Amount"].sum().unstack(fill_value=0)
st.dataframe(grouped)

st.success("Pipeline tracked with DVC and MLflow")