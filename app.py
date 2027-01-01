import re
from pathlib import Path
import streamlit as st
from process import detect_header, load_data, profile, sheet_names
from transform import NOTHING_FOUND, apply_step, resolve_step, step_warnings
from planner import make_plan, plan_warnings
from auto import run_auto
from analysis import describe_columns, report_file, run_analysis
from analyst import plan_analysis
from export import design_warnings, export_excel, inspect_workbook, track_columns

st.title("VENT ANALYST COMPANION", text_alignment="center")

file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
if file is None:
    st.info("Upload a file to start.")
    st.stop()

state = st.session_state
if state.get("file_id") != file.file_id:
    state.file_id = file.file_id
    state.table = None
    state.versions = []
    state.proposal = None   # the analysis waiting for approval
    state.approved = []     # the analyses in the report
    try:
        state.sheets = sheet_names(file, file.name)
    except Exception as error:
        state.file_id = None
        st.error(f"This file could not be opened: {error}")
        st.stop()

# Changing the table starts over, so it's locked while there is work to lose
locked = len(state.versions) > 1 or bool(state.approved)
locked_help = "Undo your changes and empty your report to choose another table." if locked else None
sheet = 0
if len(state.sheets) > 1:
    sheet = st.selectbox("Sheet", state.sheets, key=f"sheet-{file.file_id}",
                         disabled=locked, help=locked_help)
if state.get("guess_for") != (file.file_id, sheet):
    state.header_guess = detect_header(file, file.name, sheet)
    state.guess_for = (file.file_id, sheet)
header = st.number_input("Row with the column names", min_value=1, value=state.header_guess,
                         key=f"header-{file.file_id}-{sheet}", disabled=locked,
                         help=locked_help or "Change this if the column names below look wrong.")

if state.table != (sheet, header):
    try:
        table = load_data(file, file.name, sheet, header)
    except Exception as error:
        st.error(f"No table could be read from row {header}: {error}")
        st.stop()
    if table.columns.empty:
        st.info("There is no data here. Choose another sheet or row.")
        st.stop()
    state.table = (sheet, header)
    state.versions = [table]
    # For each version, the original name of every column, used to restore its design
    state.sources = [{c: c for c in state.versions[0].columns}]
    is_excel = file.name.lower().endswith(".xlsx")
    state.design = inspect_workbook(file.getvalue(), sheet, header) if is_excel else None
    state.pending = None
    state.report = None
    state.proposal = None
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
                for op in dict.fromkeys(step.op for step in plan.steps):
                    st.info(NOTHING_FOUND[op])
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
        build = lambda: export_excel(upload, original, df, sources, sheet, header)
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


def plain(text: str) -> str:
    """Show names from the data as they are, not as Markdown."""
    return re.sub(r"([\\`*_$\[\]~#:<>])", r"\\\1", text)


def show_result(result):
    for finding in result.findings:
        st.write(f"- {plain(finding)}")
    st.dataframe(result.table, hide_index=True)
    for note in result.notes:
        st.warning(plain(note) + ".")
    with st.expander("How this was worked out"):
        for step in result.steps:
            st.write(f"- {plain(step)}")


st.subheader("Ask a question about your data")
question = st.text_input("What do you want to know?",
                         placeholder="How much did prices increase over the year?")
if st.button("Analyse") and question:
    state.proposal = None
    try:
        with st.spinner("Analysing..."):
            plan = plan_analysis(question, describe_columns(df))
            state.proposal = (run_analysis(df, plan), df)
    except Exception as error:
        st.error(f"Something went wrong: {error}")

# A result is only offered for the data it was worked out from
if state.proposal and state.proposal[1] is df:
    result, _ = state.proposal
    st.markdown(f"#### {plain(result.title)}")
    show_result(result)
    approve, reject = st.columns(2)
    if approve.button("Approve and add to report"):
        state.approved.append(state.proposal)
        state.proposal = None
        st.rerun()
    if reject.button("Reject"):
        state.proposal = None
        st.rerun()

if state.approved:
    st.subheader("Your report")
    for i, (result, data) in enumerate(state.approved):
        with st.expander(plain(f"{i + 1}. {result.title}")):
            if data is not df:
                st.warning("The data has changed since this was approved. Ask again to update it.")
            show_result(result)
            if st.button("Remove from report", key=f"remove-{i}"):
                state.approved.pop(i)
                st.rerun()
    results = [result for result, _ in state.approved]
    st.download_button("Download report", data=lambda: report_file(results),
                       file_name=f"{Path(file.name).stem}_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       on_click="ignore")
