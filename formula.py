"""Work out formulas such as "[Revenues] - [Expenses]" without running them as code."""
import ast
import operator
import re

import pandas as pd

OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub,
             ast.Mult: operator.mul, ast.Div: operator.truediv}


def parse(formula: str, columns) -> tuple[ast.expr, dict]:
    """Return the formula as a tree, and the column that each name in it stands for."""
    # Longest first, so "Order Total" isn't read as "Order"
    known = sorted((c for c in columns if re.search(r"[^\W\d_]", c)), key=len, reverse=True)
    bracketed = "|".join(re.escape(f"[{c}]") for c in sorted(columns, key=len, reverse=True))
    plain = "|".join(re.escape(c) for c in known)
    lookup = {c.strip().lower(): c for c in reversed(list(columns))}
    names = {}

    def replace(match):
        text = match.group()
        name = text[1:-1] if text.startswith("[") and text.endswith("]") else text
        column = name if name in columns else lookup.get(name.strip().lower())
        if column is None:
            raise ValueError(f"There is no column named '{name}', so nothing was changed.")
        key = f"column_{len(names)}"
        names[key] = column
        return f" {key} "

    pattern = "|".join(p for p in (bracketed, r"\[[^\]]*\]", rf"(?<!\w)(?:{plain})(?!\w)" if plain else "")
                       if p)
    text = formula.replace("×", "*").replace("÷", "/").replace("−", "-")
    text = re.sub(pattern, replace, text, flags=re.IGNORECASE).strip()
    try:
        return ast.parse(text, mode="eval").body, names
    except (SyntaxError, ValueError):
        raise ValueError(f"The formula '{formula}' could not be understood.") from None


def calculate(df: pd.DataFrame, formula: str):
    def work_out(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ValueError(f"There is no column named '{node.id}', so nothing was changed.")
            column = df[names[node.id]]
            if not pd.api.types.is_numeric_dtype(column):
                raise ValueError(f"{column.name} is not numeric. Convert it to a number first.")
            return column.astype("float64")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = work_out(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](work_out(node.left), work_out(node.right))
        raise ValueError(f"The formula '{formula}' can only use columns, numbers, + - * / "
                         "and parentheses.")

    tree, names = parse(formula, df.columns)
    try:
        result = work_out(tree)
    except ZeroDivisionError:
        raise ValueError(f"The formula '{formula}' divides by zero.") from None
    if not isinstance(result, pd.Series):
        result = pd.Series(float(result), index=df.index)
    # Dividing by zero has no answer, so leave it empty
    return result.mask(result.isin([float("inf"), float("-inf")]))


def used_columns(formula: str, columns) -> list[str]:
    return list(dict.fromkeys(parse(formula, columns)[1].values()))


def unit_column(formula: str, columns) -> str | None:
    """A column whose number format suits the result, or None.

    Dollars minus dollars, or dollars times 1.2, are still dollars; dollars divided by
    dollars are not.
    """
    tree, names = parse(formula, columns)

    def unit(node):   # a column name, None for a plain number, False for a new unit
        if isinstance(node, ast.Name):
            return names.get(node.id, False)
        if isinstance(node, ast.UnaryOp):
            return unit(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = unit(node.left), unit(node.right)
            if False in (left, right):
                return False
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return left or right
            if right is None:
                return left
            return right if left is None and isinstance(node.op, ast.Mult) else False
        return None

    return unit(tree) or None
