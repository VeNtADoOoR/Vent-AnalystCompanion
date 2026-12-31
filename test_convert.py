import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import auto
from convert import parse_date, parse_number
from planner import (Plan, columns_containing, expand_steps, match_column, plan_schema,
                     plan_warnings)
from process import load_data
from transform import NOTHING_FOUND, Step, apply_step, resolve_step, step_warnings

SAMPLE = Path(__file__).with_name("tobi.csv")

def convert(values, to, **options):
    df = pd.DataFrame({"x": values})
    step = Step(op="convert_type", column="x", to=to, **options)
    new = apply_step(df, step)
    return new["x"], step_warnings(df, new, step)

def load_sample():
    with open(SAMPLE, "rb") as f:
        return load_data(f, SAMPLE.name)

class NumberTests(unittest.TestCase):
    def test_readable_formats(self):
        cases = {"$1,200.00 ": 1200, "€ 50": 50, "50 €": 50, "1 200": 1200,
                 "1\u00a0200.5": 1200.5, "-$5": -5, "$-5": -5, "($1,234.50)": -1234.5,
                 "1,234,567": 1234567, "1e3": 1000, "42": 42}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_number(pd.Series([text]))[0], expected)

    def test_unclear_values_are_not_guessed(self):
        for text in ["1,5", "1.200,50", "12,34,5", "25 kg", "abc", "12%"]:
            with self.subTest(text=text):
                self.assertTrue(pd.isna(parse_number(pd.Series([text]))[0]))

    def test_mixed_excel_column(self):
        result = parse_number(pd.Series([5, "$1,000", None, 2.5], dtype=object))
        self.assertEqual(result.dropna().tolist(), [5, 1000, 2.5])

    def test_sample_prices_survive(self):
        df = load_sample()
        for column in ["Product Price", "Order Total"]:
            step = Step(op="convert_type", column=column, to="number")
            new = apply_step(df, step)
            self.assertEqual(new[column].isna().sum(), 0)
            self.assertEqual(step_warnings(df, new, step), [])
        self.assertEqual(new["Order Total"][0], 2400)

class DateTests(unittest.TestCase):
    def check(self, values, expected, **options):
        result, warnings = convert(values, "date", **options)
        self.assertEqual(result.dt.strftime("%Y-%m-%d").tolist(), expected)
        return warnings

    def test_order_is_inferred_from_whole_column(self):
        self.assertEqual(self.check(["3/1/2023", "3/25/2023"], ["2023-03-01", "2023-03-25"]), [])
        self.assertEqual(self.check(["3/1/2023", "25/3/2023"], ["2023-01-03", "2023-03-25"]), [])

    def test_ambiguous_order_warns_unless_stated(self):
        self.assertIn("day from month", self.check(["3/1/2023"], ["2023-03-01"])[0])
        self.assertEqual(self.check(["3/1/2023"], ["2023-01-03"], day_first=True), [])

    def test_other_formats(self):
        self.check(["2023-03-01", "1 Mar 2023", "March 1, 2023"], ["2023-03-01"] * 3)
        self.check(["25/03/23", "25.03.1999"], ["2023-03-25", "1999-03-25"])
        self.assertEqual(parse_date(pd.Series(["3/25/2023 14:05"]))[0],
                         pd.Timestamp("2023-03-25 14:05"))

    def test_non_dates_are_not_guessed(self):
        result, warnings = convert(["1001", "May", "13/13/2023", "2023-03-01"], "date")
        self.assertEqual(result.notna().tolist(), [False, False, False, True])
        self.assertIn("3 of 4", warnings[0])

    def test_numeric_column_is_refused(self):
        with self.assertRaises(ValueError):
            convert([1001, 1002], "date")

    def test_sample_dates_survive(self):
        df = load_sample()
        step = Step(op="convert_type", column="Order Date", to="date")
        new = apply_step(df, step)
        self.assertEqual(new["Order Date"].isna().sum(), 0)
        self.assertEqual(step_warnings(df, new, step), [])

class WarningTests(unittest.TestCase):
    def test_counts_only_values_that_were_lost(self):
        _, warnings = convert(["$5", "abc", None, " "], "number")
        self.assertEqual(len(warnings), 1)
        self.assertIn("1 of 2", warnings[0])
        self.assertIn("`abc`", warnings[0])

    def test_missing_target_is_an_error(self):
        with self.assertRaises(ValueError):
            convert(["5"], None)

class ManualOperationTests(unittest.TestCase):
    def run_step(self, values, **step):
        return apply_step(pd.DataFrame({"x": values}), Step(column="x", **step))["x"].tolist()

    def test_text_and_mixed_columns_match_numbers(self):
        for values in (["5", "12", "C7"], pd.Series([5, 12, "C7"], dtype=object)):
            for value in (5, "5"):
                with self.subTest(values=list(values), value=value):
                    kept = self.run_step(values, op="filter_rows", operator="==", value=value)
                    self.assertEqual(kept, [values[0]])
                    replaced = self.run_step(values, op="replace_value", old_value=value, value="new")
                    self.assertEqual(replaced[0], "new")
                    self.assertEqual(replaced[1:], list(values[1:]))

    def test_model_must_give_required_fields(self):
        variants = plan_schema()["properties"]["steps"]["items"]["anyOf"]
        required = {v["properties"]["op"]["const"]: v["required"] for v in variants}
        self.assertEqual(set(required), set(Step.model_fields["op"].annotation.__args__))
        self.assertEqual(required["filter_rows"], ["op", "column", "operator", "value"])
        self.assertEqual(required["replace_value"], ["op", "column", "old_value", "value"])

    def test_missing_column_is_rejected(self):
        self.assertEqual(plan_schema()["properties"]["steps"]["items"]["anyOf"][4]
                         ["properties"]["column"], {"type": "string"})
        with self.assertRaisesRegex(ValueError, "no column named 'Unnamed'"):
            apply_step(pd.DataFrame({"City": ["Rabat"]}), Step(op="drop_columns", column="Unnamed"))

    def test_column_case_is_forgiven_but_not_guessed(self):
        self.assertEqual(match_column("city", ["City", "State"]), "City")
        self.assertEqual(match_column("Unnamed", ["City", "Unnamed: 0"]), "Unnamed")

    def test_warns_about_removals_not_mentioned(self):
        def warn(prompt, *names):
            return plan_warnings(prompt, [Step(op="drop_columns", column=n) for n in names])
        self.assertIn("`City`", warn("Remove columns named 'Unnamed'", "City", "Unnamed: 0")[0])
        self.assertEqual(warn("Remove columns named 'Unnamed'", "Unnamed: 0", "Unnamed: 1"), [])
        self.assertEqual(warn("drop city and order_date", "City", "Order Date"), [])

    def test_group_of_columns_is_found_by_code(self):
        unnamed = [f"Unnamed: {i}" for i in range(50)]
        steps = expand_steps([{"op": "drop_columns", "name_contains": "unnamed"}], ["City", *unnamed])
        self.assertEqual([s["column"] for s in steps], unnamed)
        self.assertEqual(columns_containing("id", ["Order ID", "order_id", "Paid"]),
                         ["Order ID", "order_id"])
        self.assertEqual(columns_containing("temp", ["temperature", "City"]), ["temperature"])
        for missing in ("Unnamed", ""):
            with self.assertRaises(ValueError):
                expand_steps([{"op": "drop_columns", "name_contains": missing}], ["City"])

    def test_warns_about_similar_columns_left_behind(self):
        def warn(prompt, drop, columns):
            return plan_warnings(prompt, [Step(op="drop_columns", column=drop)], columns)
        self.assertIn("`Unnamed: 14`", warn("remove unnamed columns", "Unnamed: 13",
                                            ["City", "Unnamed: 13", "Unnamed: 14"])[0])
        self.assertEqual(warn("remove Order Date", "Order Date", ["Order Date", "Order ID"]), [])

    def test_empty_columns_are_found_from_the_data(self):
        df = pd.DataFrame({"Profit": [None, None], "Unnamed: 1": [" ", None], "Zero": [0, 0],
                           "No": [False, False], "One": [None, "x"],
                           "When": pd.to_datetime([None, None])})
        step = Step(op="drop_empty_columns")
        self.assertEqual([s.column for s in resolve_step(df, step)], ["Profit", "Unnamed: 1", "When"])
        self.assertEqual(list(apply_step(df, step)), ["Zero", "No", "One"])
        self.assertEqual(resolve_step(df[["Zero"]], step), [])

    def test_only_fully_empty_rows_are_dropped(self):
        df = pd.DataFrame({"a": ["x", None, " ", None], "b": [1, None, None, 2], "c": [None] * 4})
        self.assertEqual(apply_step(df, Step(op="drop_empty_rows")).index.tolist(), [0, 3])

    def test_fill_leaves_section_headings_alone(self):
        df = pd.DataFrame({"Region": ["North", "a", "b", "South", "c"],
                           "Kind": [None, "x", "y", " ", "x"], "Size": [None, 1, 2, None, 3],
                           "Sales": [None, 10, None, None, 20]})
        for method, expected in {"mean": 15, "forward": 10}.items():
            with self.subTest(method=method):
                step = Step(op="fill_missing", column="Sales", method=method)
                new = apply_step(df, step)
                self.assertEqual(new["Sales"].fillna(-1).tolist(), [-1, 10, expected, -1, 20])
                self.assertIn("2 empty cells", step_warnings(df, new, step)[0])
                self.assertIn("`North`, `South`", step_warnings(df, new, step)[0])

    def test_fill_still_works_without_headings(self):
        for df in (pd.DataFrame({"Name": ["a", "b"], "Age": [None, 4]}),
                   pd.DataFrame({"ID": [1, 2, 3], "A": ["x", "y", None], "B": [1, 2, None],
                                 "Age": [2, 2, None]})):
            step = Step(op="fill_missing", column="Age", method="mean")
            new = apply_step(df, step)
            self.assertEqual(new["Age"].isna().sum(), 0)
            self.assertEqual(step_warnings(df, new, step), [])

    def fill_by(self, df, column, method, *groups):
        step = Step(op="fill_missing", column=column, method=method, group_by=list(groups))
        new = apply_step(df, step)
        return new[column], step_warnings(df, new, step)

    def test_fill_by_group(self):
        df = pd.DataFrame({"team": ["a", "a", "b", "a", "b", "b"], "day": [1, 1, 1, 2, 2, 2],
                           "score": [10, None, 100, 30, None, 300],
                           "tag": ["x", None, "y", "x", None, "y"]})
        for method, expected in {"mean": [20, 200], "median": [20, 200], "forward": [10, 100]}.items():
            with self.subTest(method=method):
                filled, warnings = self.fill_by(df, "score", method, "team")
                self.assertEqual(filled.tolist(), [10, expected[0], 100, 30, expected[1], 300])
                self.assertEqual(warnings, [])
        self.assertEqual(self.fill_by(df, "tag", "mode", "team")[0].tolist(), list("xxyxyy"))
        self.assertEqual(self.fill_by(df, "score", "mean", "team", "day")[0].tolist(),
                         [10, 10, 100, 30, 300, 300])

    def test_groups_without_values_stay_empty_and_warn(self):
        df = pd.DataFrame({"team": ["a", "a", "b", None], "score": [10, None, None, None],
                           "tag": ["x", None, None, None]})
        for column, method, value in [("score", "mean", 10), ("tag", "mode", "x"),
                                      ("score", "forward", 10)]:
            with self.subTest(method=method):
                filled, warnings = self.fill_by(df, column, method, "team")
                self.assertEqual(filled[1], value)
                self.assertEqual(filled.isna().tolist(), [False, False, True, True])
                self.assertIn("1 empty cells were not filled because their team is missing", warnings[0])
                self.assertIn("e.g. `b`", warnings[1])

    def test_fill_by_group_leaves_headings_alone(self):
        df = pd.DataFrame({"Region": ["North", "a", "b"], "Kind": [None, "x", "x"],
                           "Size": [None, 1, 2], "Sales": [None, 10, None]})
        filled, warnings = self.fill_by(df, "Sales", "mean", "Kind")
        self.assertEqual(filled.fillna(-1).tolist(), [-1, 10, 10])
        self.assertEqual(len(warnings), 1)
        self.assertIn("section headings", warnings[0])

    def test_bad_group_is_refused(self):
        df = pd.DataFrame({"team": ["a"], "score": [None]}).astype({"score": float})
        for group, message in (("squad", "no column named 'squad'"), ("score", "using itself")):
            with self.assertRaisesRegex(ValueError, message):
                self.fill_by(df, "score", "mean", group)

    def calculate(self, df, column, formula, **options):
        step = Step(op="calculate", column=column, formula=formula, **options)
        new = apply_step(df, step)
        return new[column].fillna(-999).tolist(), step_warnings(df, new, step)

    def test_formulas(self):
        df = pd.DataFrame({"Unit Price": [10.0, 20.0], "Price": [1, 2], "A-B": [3, 4], "2023": [5, 6]})
        for formula, expected in {
            "[Unit Price] - [Price]": [9, 18], "unit price - price": [9, 18],
            "([Unit Price] + 2) * 1.5": [18, 33], "-[Price] / 2": [-0.5, -1],
            "[A-B] × [2023]": [15, 24], "A-B - 1": [2, 3], "2023 + [Price]": [2024, 2025], "7": [7, 7],
        }.items():
            with self.subTest(formula=formula):
                self.assertEqual(self.calculate(df, "New", formula), (expected, []))

    def test_bad_formulas_are_refused(self):
        df = pd.DataFrame({"a": [1], "t": ["x"]})
        for formula, message in {
            "[b] + 1": "no column named 'b'", "b + 1": "no column named 'b'", "[t] + 1": "t is not numeric",
            "[a] ** 9": "can only use", "__import__('os').getcwd()": "can only use", "a.real": "can only use",
            "[a] +": "could not be understood", "": "needs a column", "1/0": "divides by zero",
        }.items():
            with self.subTest(formula=formula), self.assertRaisesRegex(ValueError, message):
                self.calculate(df, "x", formula)

    def test_calculation_warnings(self):
        df = pd.DataFrame({"a": [6, None, 6, 6], "b": [2, 2, 0, 3], "x": [1, None, None, 2]})
        result, warnings = self.calculate(df, "x", "[a] / [b]")
        self.assertEqual(result, [3, -999, -999, 2])
        self.assertEqual(len(warnings), 3)
        for text, warning in zip(["1 existing", "1 rows have no result because a value", "divides by zero"],
                                 warnings):
            self.assertIn(text, warning)
        self.assertEqual(self.calculate(df, "x", "[b] * 10", only_missing=True), ([1, 20, 0, 2], []))

    def test_text_in_a_number_column_is_explained(self):
        with self.assertRaisesRegex(ValueError, "'abc' is not a number"):
            apply_step(pd.DataFrame({"x": [1.0, None]}),
                       Step(op="fill_missing", column="x", method="value", value="abc"))

    def test_remove_rows_is_the_exact_opposite_of_keeping(self):
        values = [-1, 0, 5, 9, None]
        for operator, value, left in [("==", 0, [-1, 5, 9, None]), ("<", 5, [5, 9, None]),
                                      (">", 5, [-1, 0, 5, None]), ("!=", 5, [5])]:
            with self.subTest(operator=operator):
                df = pd.DataFrame({"x": values})
                kept = apply_step(df, Step(op="remove_rows", column="x", operator=operator, value=value))
                self.assertEqual([None if pd.isna(v) else v for v in kept["x"]], left)
        with self.assertRaisesRegex(ValueError, "Convert it"):
            self.run_step(["$5"], op="remove_rows", operator=">", value=1)

    def test_headings_are_removed(self):
        df = pd.DataFrame({"Item": ["Fruit", "apple", None, None, "Tools", "saw", "Total", None],
                           "Kind": [None, "red", "green", None, " ", None, None, None],
                           "Size": [None, 1, 2, 7, None, 3, None, None],
                           "Price": [None, 5, 6, None, None, 9, 20, None]})
        step = Step(op="drop_headings")
        new = apply_step(df, step)
        # A lone number, a total, a record with gaps and an empty row aren't headings
        self.assertEqual(new.index.tolist(), [1, 2, 3, 5, 6, 7])
        self.assertIn("2 heading rows would be removed: `Fruit`, `Tools`.", step_warnings(df, new, step)[0])
        self.assertEqual(resolve_step(df, step), [step])
        self.assertEqual(resolve_step(new, step), [])
        self.assertIn(step.op, NOTHING_FOUND)

    def test_headings_of_short_sections_are_found(self):
        df = pd.DataFrame([["A", None, None], ["x", 1, 2], [None] * 3, ["B", None, None], ["y", 3, 4]])
        self.assertEqual(apply_step(df, Step(op="drop_headings")).index.tolist(), [1, 2, 4])

    def test_mostly_incomplete_records_are_kept(self):
        df = pd.DataFrame({"Name": list("abcde"), "Age": [1, None, None, None, None],
                           "City": ["x", None, None, None, None]})
        self.assertEqual(resolve_step(df, Step(op="drop_headings")), [])

    def test_narrow_tables_have_no_headings(self):
        df = pd.DataFrame({"Name": ["a", "b"], "Age": [None, 4]})
        self.assertEqual(resolve_step(df, Step(op="drop_headings")), [])

    def test_ordering_text_is_refused_until_converted(self):
        df = pd.DataFrame({"x": ["$900", "$1,200", "$20"]})
        step = Step(op="filter_rows", column="x", operator=">", value=100)
        with self.assertRaisesRegex(ValueError, "Convert it"):
            apply_step(df, step)
        df = apply_step(df, Step(op="convert_type", column="x", to="number"))
        self.assertEqual(apply_step(df, step)["x"].tolist(), [900, 1200])

    def test_filter_numbers_and_dates(self):
        self.assertEqual(self.run_step([1, 5, 9], op="filter_rows", operator=">=", value=5), [5, 9])
        dates = pd.to_datetime(["2023-01-01", "2024-01-01"])
        self.assertEqual(self.run_step(dates, op="filter_rows", operator=">", value="2023-06-01"),
                         [dates[1]])

    def test_fill_methods(self):
        for method, expected in {"mean": 4, "median": 3, "mode": 3, "forward": 6}.items():
            with self.subTest(method=method):
                self.assertEqual(self.run_step([3, 3, 6, None], op="fill_missing", method=method)[-1],
                                 expected)
        self.assertEqual(self.run_step(["a", None], op="fill_missing", method="value", value="b"),
                         ["a", "b"])

    def test_other_operations(self):
        self.assertEqual(self.run_step([1, None], op="drop_missing"), [1])
        self.assertEqual(self.run_step([1, 3, 2], op="sort", ascending=False), [3, 2, 1])
        self.assertEqual(self.run_step([" a ", "b"], op="trim_text"), ["a", "b"])
        self.assertEqual(self.run_step([1, 2, 3, 4, 100], op="cap_outliers")[-1], 7)
        self.assertEqual(self.run_step([1, 2], op="replace_value", old_value=1, value=9), [9, 2])
        df = pd.DataFrame({"x": ["a", "b"], "y": [1, 1]})
        self.assertEqual(list(apply_step(df, Step(op="one_hot", column="x"))), ["y", "x_a", "x_b"])
        self.assertEqual(list(apply_step(df, Step(op="rename", column="x", new_name="z"))), ["z", "y"])
        self.assertEqual(list(apply_step(df, Step(op="drop_columns", column="x"))), ["y"])
        self.assertEqual(len(apply_step(df[["y"]], Step(op="drop_duplicates"))), 1)

@unittest.skip("Auto mode is switched off for now")
class AutoTests(unittest.TestCase):
    def test_report_keeps_loss_warning_after_fill(self):
        df = pd.DataFrame({"x": ["$10", "$20", "abc"]})
        plan = Plan(steps=[Step(op="convert_type", column="x", to="number"),
                           Step(op="fill_missing", column="x", method="median")])
        with patch("auto.make_plan", return_value=plan):
            result, report = auto.run_auto(df, "average")
        self.assertEqual(result["x"].tolist(), [10, 20, 15])
        self.assertTrue(any(line.startswith("Warning: x: 1 of 3") for line in report))

    def run_steps(self, df, *steps):
        with patch("auto.make_plan", return_value=Plan(steps=list(steps))):
            return auto.run_auto(df, "sales")

    def test_identifiers_are_never_converted_or_filled(self):
        df = pd.DataFrame({"InvoiceNo": ["536365", "C536379", "536367"],
                           "CustomerID": [17850.0, None, 13047.0]})
        result, report = self.run_steps(
            df, Step(op="convert_type", column="InvoiceNo", to="number"),
            Step(op="fill_missing", column="CustomerID", method="median"))
        pd.testing.assert_frame_equal(result, df)
        self.assertTrue(all(line.startswith("Left ") for line in report))

    def test_codes_are_kept_whatever_the_column_is_called(self):
        for values in (["85123A", "71053"], ["00123", "00456"], ["red", "blue", "5"]):
            with self.subTest(values=values):
                df = pd.DataFrame({"Label": values})
                result, _ = self.run_steps(df, Step(op="convert_type", column="Label", to="number"))
                self.assertEqual(result["Label"].tolist(), values)

    def test_mode_fill_needs_a_common_value(self):
        step = Step(op="fill_missing", column="Text", method="mode")
        varied = pd.DataFrame({"Text": [f"item {i}" for i in range(20)] + [None]})
        self.assertEqual(self.run_steps(varied, step)[0]["Text"].isna().sum(), 1)
        common = pd.DataFrame({"Text": ["UK"] * 20 + [None]})
        self.assertEqual(self.run_steps(common, step)[0]["Text"].isna().sum(), 0)

    def test_identifier_names(self):
        for name in ["InvoiceNo", "StockCode", "CustomerID", "Customer ID", "order_id",
                     "customerid", "CUSTOMERID", "Order Number"]:
            self.assertTrue(auto.is_identifier(name), name)
        for name in ["UnitPrice", "Quantity", "Paid", "Valid", "Description", "InvoiceDate", "Country"]:
            self.assertFalse(auto.is_identifier(name), name)

    def test_model_is_told_prices_and_dates_are_convertible(self):
        with patch("auto.make_plan", return_value=Plan(steps=[])) as make_plan:
            auto.run_auto(load_sample(), "sales")
        info = make_plan.call_args.args[1]
        self.assertEqual(info["Product Price"]["numeric_share"], 1)
        self.assertEqual(info["Order Date"]["date_share"], 1)
        self.assertEqual(info["Order ID"]["date_share"], 0)

if __name__ == "__main__":
    unittest.main()
