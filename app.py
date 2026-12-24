import streamlit as st
from process import load_data, profile
from transform import apply_step, step_warnings
from planner import make_plan
from auto import run_auto

st.title("VENT ANALYST COMPANION", text_alignment="center")

file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
if file is None:
    st.info("Upload a file to start.")
    st.stop()

state = st.session_state
if state.get("file_id") != file.file_id:
    state.file_id = file.file_id
    state.versions = [load_data(file, file.name)]
    state.pending = None
    state.report = None
df = state.versions[-1]

st.subheader("Preview")
st.dataframe(df.head(50))

st.subheader("Column profile")
st.dataframe(profile(df), hide_index=True)
st.write("Duplicate rows:", int(df.duplicated().sum()))

mode = "Manual"

if mode == "Auto":
    goal = st.text_input("What is your goal?")
    if st.button("Clean automatically") and goal:
        try:
            with st.spinner("Cleaning..."):
                result, state.report = run_auto(df, goal)
            state.versions.append(result)
            state.pending = None
            st.rerun()
        except Exception as error:
            st.error(f"Something went wrong: {error}")
    for line in state.get("report") or []:
        if line.startswith("Warning: "):
            st.warning(line.removeprefix("Warning: "))
        else:
            st.write(line)
else:
    st.subheader("Clean with a prompt")
    request = st.text_input("What should change?")

    if st.button("Preview") and request:
        state.pending = None
        try:
            with st.spinner("Planning..."):
                plan = make_plan(request, df.dtypes.astype(str).to_dict())
            result, warnings = df, []
            for step in plan.steps:
                new = apply_step(result, step)
                warnings += step_warnings(result, new, step)
                result = new
            if plan.steps:
                state.pending = (plan.steps, result, warnings)
            else:
                st.warning("I can't do that with the available operations.")
        except Exception as error:
            st.error(f"Something went wrong: {error}")

    if state.pending:
        steps, result, warnings = state.pending
        for step in steps:
            st.write(step.model_dump(exclude_none=True))
        for warning in warnings:
            st.warning(warning)
        st.write(f"Rows: {len(df)} → {len(result)}, columns: {df.shape[1]} → {result.shape[1]}")
        st.dataframe(result.head(50))
        if st.button("Apply"):
            state.versions.append(result)
            state.pending = None
            st.rerun()

if len(state.versions) > 1 and st.button("Undo"):
    state.versions.pop()
    state.pending = None
    state.report = None
    st.rerun()