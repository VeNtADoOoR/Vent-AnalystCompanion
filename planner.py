import json
from openai import OpenAI
from pydantic import BaseModel
from transform import Step

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "qwen3:8b"

class Plan(BaseModel):
    steps: list[Step]

def make_plan(prompt: str, columns: dict) -> Plan:
    instructions = (
        "You plan data cleaning. Reply with JSON only, matching this schema: "
        f"{json.dumps(Plan.model_json_schema())} "
        f"Columns and types: {json.dumps(columns)} "
        "filter_rows KEEPS matching rows, so to remove rows use the opposite condition. "
        "If the request is not supported, return an empty steps list."
    )
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_schema", "json_schema": {
            "name": "plan", "schema": Plan.model_json_schema()}},
        reasoning_effort="none",
    )
    return Plan.model_validate_json(reply.choices[0].message.content)

if __name__ == "__main__":
    columns = {"name": "str", "age": "str", "city": "str"}
    plan = make_plan("Remove duplicates, make age a number, fill missing ages with the median", columns)
    for step in plan.steps:
        print(step.model_dump(exclude_none=True))