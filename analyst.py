"""Turn a question in plain words into an analysis the code can carry out."""
import json

from analysis import AGGREGATES, FREQUENCIES, Analysis
from planner import MODEL, client, match_column

COLUMNS = {"type": "array", "items": {"type": "string"}}


def analysis_schema() -> dict:
    """One shape per kind of analysis, so the model can't leave out what it needs."""
    condition = {"type": "object", "additionalProperties": False, "required": ["column", "operator", "value"],
                 "properties": {"column": {"type": "string"},
                                "operator": {"enum": ["==", "!=", ">", ">=", "<", "<="]},
                                "value": {"type": ["number", "string"]}}}
    measure = {"aggregate": {"enum": list(AGGREGATES)}, "measure": {"type": "string"}}
    dated = {"date": {"type": "string"}, "period": {"enum": list(FREQUENCIES)}}
    filters = {"filters": {"type": "array", "items": condition}}
    ranking = {"order": {"enum": ["highest_first", "lowest_first"]}, "limit": {"type": "integer"}}

    def shape(kind, fields, optional=()):
        fields = {"kind": {"const": kind}, **fields}
        return {"type": "object", "properties": fields, "additionalProperties": False,
                "required": [f for f in fields if f not in optional]}

    title = {"title": {"type": "string"}}
    return {"anyOf": [
        shape("summary", {**title, **measure, "group_by": COLUMNS, **filters, **ranking}, ["limit"]),
        shape("trend", {**title, **measure, **dated, "group_by": COLUMNS, **filters}),
        shape("growth", {**title, **measure, **dated, "group_by": COLUMNS, **filters, **ranking}, ["limit"]),
        shape("unsupported", {"reason": {"type": "string"}}),
    ]}


def plan_analysis(question: str, columns: dict) -> Analysis:
    schema = analysis_schema()
    instructions = (
        "You are a data analyst. Choose the analysis that answers the question; code will carry it "
        f"out. Reply with JSON only, matching this schema: {json.dumps(schema)} "
        f"Columns: {json.dumps(columns, ensure_ascii=False)} "
        "kind: summary compares groups or gives one figure; trend follows a measure period by period; "
        "growth compares the first period with the last, to find which groups rose or fell the most; "
        "unsupported is for questions these columns can't answer, such as a change over time "
        "without a date column. "
        "measure is a column name in square brackets, or a formula of them with + - * / ( ), such as "
        "[Quantity] * [Price]. Use sum for amounts and quantities, mean for prices, rates and scores, "
        "count_rows to count records, count_distinct to count different values of a column. "
        "group_by lists the columns to split by, and is empty if the question doesn't ask for a split. "
        "period: choose month for a change within a year, and year for a change over several years, "
        "unless the question says otherwise. "
        "filters holds only the conditions stated in the question, otherwise it is empty. For a year "
        "such as 2023, filter the date column with >= 2023-01-01 and < 2024-01-01. "
        "limit is only for questions asking for a number of results, such as the top 5. "
        "title is a short heading without any figures. Use only the listed column names. "
        'Example: "How did salaries change during the year?" gives {"kind": "trend", "title": '
        '"Average salary by month", "aggregate": "mean", "measure": "[Salary]", "date": "Paid On", '
        '"period": "month", "group_by": [], "filters": []}. '
        'Example: "Which team\'s salaries rose the most?" gives {"kind": "growth", "title": '
        '"Salary growth by team", "aggregate": "mean", "measure": "[Salary]", "date": "Paid On", '
        '"period": "month", "group_by": ["Team"], "filters": [], "order": "highest_first"}. '
    )
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": instructions}, {"role": "user", "content": question}],
        response_format={"type": "json_schema", "json_schema": {"name": "analysis", "schema": schema}},
        temperature=0,
        reasoning_effort="none",
    )
    answer = json.loads(reply.choices[0].message.content)
    if answer["kind"] == "unsupported":
        raise ValueError(f"This question can't be answered with this data. {answer['reason']}")
    plan = Analysis(**answer)
    plan.group_by = [match_column(name, columns) for name in plan.group_by]
    plan.date = match_column(plan.date, columns)
    for condition in plan.filters:
        condition.column = match_column(condition.column, columns)
    return plan
