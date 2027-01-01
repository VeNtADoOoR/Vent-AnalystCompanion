import unittest
from io import BytesIO

import openpyxl
import pandas as pd

from analysis import Analysis, Result, describe_columns, kind_of, report_file, run_analysis

SALES = pd.DataFrame({
    "Product": ["A", "B", "A", "B", "A", "B"],
    "Price": ["$10", "$20", "$11", "$20", "$15", "$10"],
    "Qty": [1, 2, 3, 4, 5, 6],
    "Sold": ["2023-01-01", "2023-01-31", "2023-02-10", "2023-02-11", "2023-03-01", "2023-03-31"]})

def run(df=SALES, **plan):
    return run_analysis(df, Analysis(**{"kind": "summary", "title": "T", "aggregate": "sum", **plan}))

class AnalysisTests(unittest.TestCase):
    def test_trend_does_every_step(self):
        before = SALES.copy()
        result = run(kind="trend", aggregate="mean", measure="[Price]", date="Sold", period="month")
        self.assertEqual(result.table["Month"].tolist(), ["2023-01", "2023-02", "2023-03"])
        self.assertEqual(result.table["Average Price"].tolist(), [15, 15.5, 12.5])
        self.assertEqual(result.table["Change"].tolist()[1:], [0.5, -3])
        self.assertEqual(result.table["Change %"].tolist()[1:], [3.3, -19.4])
        self.assertIn("from 15 (2023-01) to 12.50 (2023-03): -2.50 (-16.7%)", result.findings[0])
        self.assertIn("Read Price as numbers", result.steps)
        self.assertEqual(result.notes, [])
        pd.testing.assert_frame_equal(SALES, before)

    def test_grouped_trend_compares_within_each_group(self):
        table = run(kind="trend", aggregate="mean", measure="Price", date="Sold", period="month",
                    group_by=["Product"]).table
        self.assertEqual(table["Change"].fillna(-99).tolist(), [-99, 1, 4, -99, 0, -10])

    def test_growth_ranks_groups(self):
        plan = dict(kind="growth", aggregate="mean", measure="[Price]", date="Sold", period="month",
                    group_by=["Product"])
        result = run(**plan)
        self.assertEqual(result.table["Product"].tolist(), ["A", "B"])
        self.assertEqual(result.table["Change %"].tolist(), [50, -50])
        self.assertIn("1 went up, 1 went down", result.findings[0])
        self.assertIn("Biggest increase: A went from 10", result.findings[1])
        self.assertEqual(run(**plan, order="lowest_first", limit=1).table["Product"].tolist(), ["B"])

    def test_growth_without_groups_shows_every_period(self):
        result = run(kind="growth", aggregate="mean", measure="Price", date="Sold", period="month")
        self.assertEqual(result.table["Month"].tolist(), ["2023-01", "2023-02", "2023-03"])

    def test_no_dates_is_explained(self):
        with self.assertRaisesRegex(ValueError, "no column with dates"):
            run(SALES.drop(columns="Sold"), kind="trend", measure="Qty", date="Paid On", period="month")

    def test_summary_with_formula_share_and_filter(self):
        result = run(measure="[Qty] * [Price]", group_by=["Product"])
        self.assertEqual(result.table["Total Qty * Price"].tolist(), [180, 118])
        self.assertEqual(result.table["Share %"].tolist(), [60.4, 39.6])
        result = run(measure="Qty", filters=[{"column": "Price", "operator": ">", "value": 10}])
        self.assertEqual(result.table.iloc[0, 0], 14)
        result = run(measure="Qty", filters=[{"column": "Sold", "operator": ">=", "value": "2023-03-01"}])
        self.assertEqual(result.table.iloc[0, 0], 11)

    def test_counts(self):
        self.assertEqual(run(aggregate="count_rows").table.iloc[0, 0], 6)
        self.assertEqual(run(aggregate="count_distinct", measure="[Product]").table.iloc[0, 0], 2)
        self.assertEqual(run(aggregate="count_rows", group_by=["Product"]).table.iloc[:, 1].tolist(), [3, 3])

    def test_warnings_about_the_data(self):
        df = pd.DataFrame({"D": ["2023-01-10", "2023-02-01", "2023-04-10", None],
                           "V": ["1", "2", "3", "4"]})
        notes = " | ".join(run(df, kind="trend", measure="V", date="D", period="month").notes)
        for text in ("1 rows without a D", "first month only has data from 2023-01-10",
                     "last month only has data until 2023-04-10", "1 months in between have no data"):
            self.assertIn(text, notes)
        df = pd.DataFrame({"V": ["1"] * 19 + ["n/k"]})
        self.assertIn("1 values in V could not be read", run(df, measure="V").notes[0])

    def test_headings_are_left_out(self):
        df = pd.DataFrame({"City": ["USA", "a", "b"], "Kind": [None, "x", "y"], "Size": [None, 1, 2],
                           "Sales": [None, 5, 6]})
        result = run(df, aggregate="count_rows", group_by=["City"])
        self.assertEqual(sorted(result.table["City"]), ["a", "b"])
        self.assertIn("1 section heading", result.steps[0])

    def test_awkward_questions(self):
        one = SALES.head(1)
        dated = dict(kind="growth", aggregate="mean", measure="Price", date="Sold", period="month")
        self.assertIn("only one month", run(one, **dated).findings[0])
        for plan, message in [(dict(measure="Cost"), "no column named 'Cost'"),
                              (dict(measure="Qty", group_by=["Shop"]), "no column named 'Shop'"),
                              (dict(measure="Product"), "not numeric"), (dict(measure=""), "which column"),
                              ({**dated, "date": "Product"}, "doesn't contain dates"),
                              (dict(measure="Qty", filters=[{"column": "Product", "operator": "==",
                                                             "value": "Z"}]), "No rows are left")]:
            with self.subTest(plan=plan), self.assertRaisesRegex(ValueError, message):
                run(**plan)

    def test_column_descriptions(self):
        self.assertEqual([kind_of(SALES[c]) for c in SALES], ["text", "number", "number", "date"])
        self.assertEqual(describe_columns(SALES)["Sold"], "date, 2023-01-01 to 2023-03-31")

    def test_report_file(self):
        table = pd.DataFrame({"a": ["=1+1", None], "b": [1, 2.5]})
        result = Result("Sales: by/month [long title that goes on and on]", table, ["=x"], ["s"], ["n"])
        wb = openpyxl.load_workbook(BytesIO(report_file([result, result])))
        self.assertEqual(len(wb.sheetnames), 3)
        ws = wb.worksheets[1]
        self.assertEqual((ws["A2"].value, ws["A2"].data_type, ws["A3"].value, ws["B3"].value),
                         ("=1+1", "s", None, 2.5))
        self.assertEqual(wb["Summary"]["A2"].data_type, "s")

if __name__ == "__main__":
    unittest.main()
