import json
import re
from openai import OpenAI
from pydantic import BaseModel
from transform import Step

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "qwen3:8b"

class Plan(BaseModel):
    steps: list[Step]

def plan_schema() -> dict:
    """List the fields each operation needs, so the model can't leave one out."""
    column = {"column": {"type": "string"}}
    value = {"type": ["number", "string"]}
    flag = {"type": "boolean"}
    condition = {"operator": {"enum": ["==", "!=", ">", ">=", "<", "<="]}, "value": value}

    def step(op, fields, optional=()):
        return {"type": "object", "properties": {"op": {"const": op}, **fields},
                "required": ["op", *(f for f in fields if f not in optional)],
                "additionalProperties": False}

    steps = [
        step("drop_duplicates", {}),
        step("drop_missing", column, optional=["column"]),
        step("fill_missing", {**column, "method": {"enum": ["mean", "median", "mode", "forward"]}}),
        step("fill_missing", {**column, "method": {"const": "value"}, "value": value}),
        step("fill_missing", {**column, "method": {"enum": ["mean", "median", "mode", "forward"]},
                              "group_by": {"type": "array", "items": {"type": "string"},
                                           "minItems": 1}}),
        step("convert_type", {**column, "to": {"const": "number"}}),
        step("convert_type", {**column, "to": {"const": "date"}, "day_first": flag},
             optional=["day_first"]),
        step("filter_rows", {**column, **condition}),
        step("remove_rows", {**column, **condition}),
        step("drop_columns", column),
        step("drop_columns", {"name_contains": {"type": "string"}}),
        step("drop_empty_columns", {}),
        step("drop_empty_rows", {}),
        step("drop_headings", {}),
        step("calculate", {**column, "formula": {"type": "string"}, "only_missing": flag},
             optional=["only_missing"]),
        step("rename", {**column, "new_name": {"type": "string"}}),
        step("sort", {**column, "ascending": flag}),
        step("trim_text", column),
        step("replace_value", {**column, "old_value": value, "value": value}),
        step("cap_outliers", column),
        step("one_hot", column),
    ]
    return {"type": "object", "required": ["steps"], "additionalProperties": False,
            "properties": {"steps": {"type": "array", "items": {"anyOf": steps}}}}

def make_plan(prompt: str, columns: dict) -> Plan:
    schema = plan_schema()
    instructions = (
        "You plan data cleaning. Reply with JSON only, matching this schema: "
        f"{json.dumps(schema)} "
        f"Columns and types: {json.dumps(columns)} "
        "filter_rows keeps only the rows that match the condition; remove_rows deletes them. "
        "Write the condition exactly as the request states it, never reversed. "
        'convert_type needs to="number" or to="date". Currency symbols and thousands '
        "separators are handled. For dates, set day_first only if the user states the order. "
        "If the request is not supported, return an empty steps list. "
        "sort uses ascending true or false. trim_text removes extra spaces. "
        "replace_value changes cell contents from old_value to value; "
        "rename only changes a column's title. "
        "cap_outliers limits extreme numbers. "
        "fill_missing with method value needs value; forward copies the row above. "
        "calculate sets a column, new or existing, from a formula with + - * / ( ), numbers and "
        "column names in square brackets; never put a formula in value. Set only_missing to true "
        "only if the request says to fill just the missing or empty cells. "
        "Add group_by, a list of columns, only when the request asks to fill per, by, or for each "
        "group; otherwise leave it out. "
        "To change several columns, use one step for each column. "
        "To drop a group of columns that share a word in their name, use a single drop_columns "
        "step with name_contains; to drop specific columns, use column. "
        "You can't see the data, so never guess which columns or rows are empty: "
        "drop_empty_columns finds and removes all columns without any data, and drop_empty_rows "
        "all rows without any data. drop_headings finds and removes section heading rows, which hold "
        "only a title or group name between the records. drop_missing removes rows with at least one missing value. "
        "Use the column names listed above. If the request names a column that is not listed, "
        "use that name as written, never a different column. "
        "Only include steps the request asks for, and only filter on values it mentions. "
        'Example: "Change red to blue in color" gives {"steps": [{"op": "replace_value", '
        '"column": "color", "old_value": "red", "value": "blue"}]}. '
        'Example: "Remove rows with color red" gives {"steps": [{"op": "remove_rows", '
        '"column": "color", "operator": "==", "value": "red"}]}. '
        'Example: "Fill missing size with the average of each color" gives {"steps": [{"op": '
        '"fill_missing", "column": "size", "method": "mean", "group_by": ["color"]}]}. '
        'Example: "Fill the area column with : width x height" gives {"steps": [{"op": '
        '"calculate", "column": "area", "formula": "[width] * [height]"}]}. '
        'Example: "Remove all the columns named temp" gives {"steps": [{"op": "drop_columns", '
        '"name_contains": "temp"}]}. '
    )
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_schema", "json_schema": {
            "name": "plan", "schema": schema}},
        temperature=0,
        reasoning_effort="none",
    )
    steps = expand_steps(json.loads(reply.choices[0].message.content)["steps"], columns)
    plan = Plan(steps=steps)
    for step in plan.steps:
        step.column = match_column(step.column, columns)
        if step.group_by:
            step.group_by = [match_column(name, columns) for name in step.group_by]
    return plan

def expand_steps(steps: list[dict], columns) -> list[dict]:
    """Turn "drop columns containing X" into one step per matching column."""
    expanded = []
    for step in steps:
        text = step.pop("name_contains", None)
        if text is None:
            expanded.append(step)
            continue
        found = columns_containing(text, columns)
        if not found:
            raise ValueError(f"There is no column with '{text}' in its name, so nothing was changed.")
        expanded += [{"op": "drop_columns", "column": name} for name in found]
    return expanded

def columns_containing(text, columns):
    """Prefer whole words, so "id" finds "Order ID" and not "Paid"."""
    text = text.strip().lower()
    if not text:
        return []
    whole = rf"(?<![^\W\d_]){re.escape(text)}(?![^\W\d_])"
    return ([c for c in columns if re.search(whole, c.lower())]
            or [c for c in columns if text in c.lower()])

def match_column(name, columns):
    """Accept a column written with different capitals or outer spaces."""
    if name is None or name in columns:
        return name
    same = [c for c in columns if c.strip().lower() == name.strip().lower()]
    return same[0] if len(same) == 1 else name

def plan_warnings(prompt: str, steps: list[Step], columns=()) -> list[str]:
    """Point out removed columns the request doesn't mention, and similar ones left behind."""
    def words(text):
        return set(re.findall(r"[^\W_]+", text.lower()))

    asked = words(prompt)
    dropped = [s.column for s in steps if s.op == "drop_columns"
               and s.column.lower() not in prompt.lower()]
    unasked = [name for name in dropped if not words(name) & asked]
    # "Unnamed: 13" only partly matches the request "unnamed", so "Unnamed: 14" should go too
    partial = [words(name) & asked for name in dropped
               if words(name) & asked and not words(name) <= asked]
    kept = [c for c in columns if c not in {s.column for s in steps if s.op == "drop_columns"}
            and any(shared <= words(c) for shared in partial)]
    warnings = []
    for names, message in [
        (unasked, "Your request doesn't mention these columns, but they would be removed: "),
        (kept, "These columns have similar names but would be kept: "),
    ]:
        if names:
            warnings.append(message + ", ".join(f"`{name}`" for name in names))
    return warnings

if __name__ == "__main__":
    columns = {"name": "str", "age": "str", "city": "str"}
    plan = make_plan("Remove duplicates, make age a number, fill missing ages with the median", columns)
    for step in plan.steps:
        print(step.model_dump(exclude_none=True))