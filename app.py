from pathlib import Path
import streamlit as st
from process import load_data, profile
from transform import apply_step, resolve_step, step_warnings
from planner import make_plan, plan_warnings
from auto import run_auto
from export import design_warnings, export_excel, inspect_workbook, track_columns

st.title("VENT ANALYST COMPANION", text_alignment="center")

file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
if file is None:
    st.info("Upload a file to start.")
    st.stop()

state = st.session_state
if state.get("file_id") != file.file_id:
    state.file_id = file.file_id
    state.versions = [load_data(file, file.name)]
    # For each version, the original name of every column, used to restore its design
    state.sources = [{c: c for c in state.versions[0].columns}]
    is_excel = file.name.lower().endswith(".xlsx")
    state.design = inspect_workbook(file.getvalue()) if is_excel else None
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
            state.sources.append(state.sources[-1])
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
            result, warnings = df, plan_warnings(request, plan.steps, df.columns)
            steps = []
            for planned in plan.steps:
                for step in resolve_step(result, planned):
                    new = apply_step(result, step)
                    warnings += step_warnings(result, new, step)
                    result = new
                    steps.append(step)
            if steps:
                state.pending = (steps, result, warnings)
            elif plan.steps:
                st.info("There are no fully empty columns, so nothing was changed.")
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
            state.sources.append(track_columns(state.sources[-1], steps))
            state.pending = None
            st.rerun()

if len(state.versions) > 1 and st.button("Undo"):
    state.versions.pop()
    state.sources.pop()
    state.pending = None
    state.report = None
    st.rerun()

if len(state.versions) > 1:
    name = f"{Path(file.name).stem}_cleaned"
    original, sources, design = state.versions[0], state.sources[-1], state.design
    # The file is built on click, so large datasets don't slow the page down
    if design and "csv_only" not in design:
        upload = file.getvalue()
        build = lambda: export_excel(upload, original, df, sources)
        name, mime = name + ".xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        build = lambda: df.to_csv(index=False).encode("utf-8-sig")
        name, mime = name + ".csv", "text/csv"
    st.download_button("Download cleaned dataset", data=build, file_name=name, mime=mime,
                       on_click="ignore")
    if design:
        lost = design_warnings(design, original, df, sources)
        if lost:
            st.warning("Some of the design may change in the download:\n"
                       + "\n".join(f"- {line}" for line in lost))
