import streamlit as st
from process import load_data, profile

st.title("VENT ANALYST COMPANION", text_alignment="center")

file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
if file is None:
    st.info("Upload a file to start.")
    st.stop()

df = load_data(file, file.name)

st.subheader("Preview")
st.dataframe(df.head(50))

st.subheader("Column profile")
st.dataframe(profile(df), hide_index=True)
st.write("Duplicate rows:", int(df.duplicated().sum()))