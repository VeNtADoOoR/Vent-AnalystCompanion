import json
from openai import OpenAI
from pydantic import BaseModel
from transform import Step

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "qwen3:8b"

class Plan(BaseModel):
    steps: list[Step]

def plan_schema(columns=None) -> dict:
    """List the fields each operation needs, so the model can't leave one out."""
    column = {"column": {"enum": list(columns)} if columns else {"type": "string"}}
    value = {"type": ["number", "string"]}
    flag = {"type": "boolean"}

    def step(op, fields, optional=()):
        return {"type": "object", "properties": {"op": {"const": op}, **fields},
                "required": ["op", *(f for f in fields if f not in optional)],
                "additionalProperties": False}

    steps = [
        step("drop_duplicates", {}),
        step("drop_missing", column, optional=["column"]),
        step("fill_missing", {**column, "method": {"enum": ["mean", "median", "mode", "forward"]}}),
        step("fill_missing", {**column, "method": {"const": "value"}, "value": value}),
        step("convert_type", {**column, "to": {"const": "number"}}),
        step("convert_type", {**column, "to": {"const": "date"}, "day_first": flag},
             optional=["day_first"]),
        step("filter_rows", {**column, "operator": {"enum": ["==", "!=", ">", ">=", "<", "<="]},
                             "value": value}),
        step("drop_columns", column),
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
    # Column names are listed once in the prompt, to fit wide tables in the model's context
    instructions = (
        "You plan data cleaning. Reply with JSON only, matching this schema: "
        f"{json.dumps(plan_schema())} "
        f"Columns and types: {json.dumps(columns)} "
        "filter_rows KEEPS matching rows, so to remove rows use the opposite condition. "
        'convert_type needs to="number" or to="date". Currency symbols and thousands '
        "separators are handled. For dates, set day_first only if the user states the order. "
        "If the request is not supported, return an empty steps list. "
        "sort uses ascending true or false. trim_text removes extra spaces. "
        "replace_value changes cell contents from old_value to value; "
        "rename only changes a column's title. "
        "cap_outliers limits extreme numbers. "
        "fill_missing with method value needs value; forward copies the row above. "
        "To change several columns, use one step for each column. "
        "Only include steps the request asks for, and only filter on values it mentions. "
        'Example: "Change red to blue in color" gives {"steps": [{"op": "replace_value", '
        '"column": "color", "old_value": "red", "value": "blue"}]}. '
        'Example: "Remove rows with color red" gives {"steps": [{"op": "filter_rows", '
        '"column": "color", "operator": "!=", "value": "red"}]}. '
    )
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_schema", "json_schema": {
            "name": "plan", "schema": plan_schema(columns)}},
        temperature=0,
        reasoning_effort="none",
    )
    return Plan.model_validate_json(reply.choices[0].message.content)

if __name__ == "__main__":
    columns = {"name": "str", "age": "str", "city": "str"}
    plan = make_plan("Remove duplicates, make age a number, fill missing ages with the median", columns)
    for step in plan.steps:
        print(step.model_dump(exclude_none=True))